"""
gsc.py - shared library for the gSC thesis notebooks.

gSC is the one-class classifier of Aguilera et al. (2021), "Depression and anorexia detection
in social media as a one-class classification problem", Applied Intelligence 51:6088-6103.
It learns only from positive users and scores a new user by how strongly it is "attracted"
to them:

    (9)  mass(d)        = (1 + number of lexicon words in d) / (1 + number of words in d)
    (1)  strength(u, i) = mass(u) * mass(i) / dist(u, i)^2,      dist = 1 - cosine(u, i)
    (6)  S_trg(u)       = mean strength between u and the N training positives
    (7)  S_ref          = mean strength between pairs of distinct training positives
    (8)  u is positive  if S_trg(u) / S_ref >= beta                (beta = 0.5 here)
    (10) rel(w)         = TF(w) * IDF(w)     ranks candidate words for the data-based lexicon

The mass comes from a lexicon (the "lexical" component) and the distance from a language-model
embedding (the "semantic" component). The notebooks switch each one off to measure what it adds.

Contents
    1. gSC core              masses, S_ref, ratios, classification, the two ablations
    2. Lexicons              first-person sentences, data-based (DB) lexicon, recipes, noise lists
    3. Project folders       where data, lexicons, caches and results live
    4. Corpora               loaders for eRisk, MentalRiskES and SAD
    5. Embeddings            transformer / SBERT embeddings with an on-disk cache
    6. Evaluation protocol   user-level data with its splits (CV in Spanish, official split in English)
    7. Statistics & results  trivial baseline, paired bootstrap, results file

Choices that differ from the paper, all declared in the thesis:
    - Distances are floored at MIN_DIST and strengths capped at MAX_STRENGTH, so that a
      near-duplicate document cannot dominate the mean (the paper does not mention this).
    - An empty document gets mass 0. Equation (9) would give it 1, the largest possible mass,
      and it would be classified positive with maximum confidence.
"""

import json
import math
import os
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

BETA = 0.5      # decision threshold on S_trg / S_ref, as in the paper
SEED = 42       # every random choice (folds, bootstrap, subsamples) starts from this seed


# =============================================================================================
# 1. gSC core
# =============================================================================================

MIN_DIST = 1e-3       # smallest distance allowed (cosine ~ 1 would make the strength explode)
MAX_STRENGTH = 1e6    # largest strength allowed between two documents


def _unit_rows(X):
    """Rows scaled to length 1, so that a dot product is a cosine similarity."""
    X = np.asarray(X, dtype=np.float64)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    norm[norm == 0] = 1e-12
    return X / norm


def calculate_mass(text, lexicon):
    """Equation (9): (1 + lexicon words in the text) / (1 + words in the text).

    Words are lowercase \\w+ tokens, so multi-word lexicon entries ("pro ana") never match.
    """
    words = re.findall(r'\w+', str(text).lower())
    if not words:
        return 0.0                       # empty document: see the module docstring
    lexicon = set(lexicon)
    hits = sum(count for word, count in Counter(words).items() if word in lexicon)
    return (1.0 + hits) / (1.0 + len(words))


def masses_for(texts, lexicon):
    """Mass of every text, as an array."""
    return np.array([calculate_mass(t, lexicon) for t in texts])


def compute_S_ref(X_train, m_train):
    """Equation (7): mean strength over all ordered pairs (i, j), i != j, of training positives."""
    n = len(X_train)
    if n < 2:
        return 1e-10
    Xr = _unit_rows(X_train)
    dist = np.maximum(1 - np.clip(Xr @ Xr.T, -1, 1), MIN_DIST)
    strength = np.minimum(np.outer(m_train, m_train) / dist**2, MAX_STRENGTH)
    np.fill_diagonal(strength, 0.0)
    return strength.sum() / (n * (n - 1))


def compute_ratios(X_test, X_train, m_test, m_train, S_ref):
    """Equations (6) and (8): S_trg(u) / S_ref for every test document u."""
    if S_ref <= 0 or len(X_train) == 0:
        return np.zeros(len(X_test))
    cos = np.clip(_unit_rows(X_test) @ _unit_rows(X_train).T, -1, 1)
    dist = np.maximum(1 - cos, MIN_DIST)
    strength = np.minimum(np.outer(m_test, m_train) / dist**2, MAX_STRENGTH)
    return strength.mean(axis=1) / S_ref


def gsc_ratios(X_test, X_train, m_test, m_train):
    """Full gSC: S_ref from the training positives, then the ratio of every test document."""
    return compute_ratios(X_test, X_train, m_test, m_train, compute_S_ref(X_train, m_train))


def classify(ratios, beta=BETA):
    """1 = positive (ratio >= beta), 0 = negative."""
    return (np.asarray(ratios) >= beta).astype(int)


def ratios_semantics_only(X_test, X_train):
    """Ablation without the lexicon: every mass is 1, only the embedding distance matters."""
    return gsc_ratios(X_test, X_train, np.ones(len(X_test)), np.ones(len(X_train)))


def ratios_lexicon_only(m_test, m_train):
    """Ablation without the semantics: every distance is the same constant (1).

    The ratio becomes m(u) * mean(m_train) / mean_{i != j}(m_i * m_j): the test mass times a
    constant of the training set. It therefore ranks documents exactly like a classifier that
    uses only the lexicon (the notebooks assert this).
    """
    n = len(m_train)
    s_ref = (m_train.sum()**2 - (m_train**2).sum()) / (n * (n - 1))   # mean of m_i * m_j, i != j
    return m_test * m_train.mean() / s_ref


def sentence_ratios(X_test, X_train, m_test, m_train, block=1000):
    """gSC ratio of each test sentence against the training sentences, in blocks.

    Same equations as compute_S_ref / compute_ratios, in float32 and block by block, because at
    sentence level there can be ~190,000 sentences and the full matrix does not fit in memory.
    Also returns each test sentence's highest cosine to a training sentence, used to flag
    near-duplicates.
    """
    m_test, m_train = np.asarray(m_test, np.float32), np.asarray(m_train, np.float32)
    Xtr = X_train / (np.linalg.norm(X_train, axis=1, keepdims=True) + 1e-12)
    n = len(Xtr)
    s_ref = 0.0
    for k in range(0, n, block):
        cos = np.clip(Xtr[k:k + block] @ Xtr.T, -1, 1)
        strength = np.minimum(np.outer(m_train[k:k + block], m_train)
                              / np.maximum(1 - cos, MIN_DIST)**2, MAX_STRENGTH)
        rows = np.arange(k, min(k + block, n))
        strength[rows - k, rows] = 0.0                       # exclude i == j
        s_ref += strength.sum(dtype=np.float64)
    s_ref /= n * (n - 1)
    Xte = X_test / (np.linalg.norm(X_test, axis=1, keepdims=True) + 1e-12)
    ratio, max_cos = np.empty(len(Xte)), np.empty(len(Xte))
    for k in range(0, len(Xte), block):
        cos = np.clip(Xte[k:k + block] @ Xtr.T, -1, 1)
        strength = np.minimum(np.outer(m_test[k:k + block], m_train)
                              / np.maximum(1 - cos, MIN_DIST)**2, MAX_STRENGTH)
        ratio[k:k + block] = strength.mean(axis=1) / s_ref
        max_cos[k:k + block] = cos.max(axis=1)
    return ratio, max_cos


# =============================================================================================
# 2. Lexicons
# =============================================================================================

FIRST_PERSON = {
    'es': {'yo', 'mi', 'me', 'mí', 'mis', 'conmigo', 'mío', 'mía', 'míos', 'mías'},
    'en': {'i', 'my', 'me', 'mine', 'myself'},
}


def extract_personal_phrases(text, lang='es', as_list=False, min_words=1):
    """Sentences with a first-person singular pronoun (the paper's definition, footnote 5).

    Sentences are split on . ! ? and line breaks. as_list=True returns the sentences;
    otherwise they are joined into one string.
    """
    pronouns = FIRST_PERSON[lang]
    keep = []
    for sentence in re.split(r'[.!?\n]', str(text).lower()):
        tokens = re.findall(r'\w+', sentence)
        if len(tokens) >= min_words and set(tokens) & pronouns:
            keep.append(sentence.strip())
    return keep if as_list else ' '.join(keep)


def build_db_lexicon(positive_texts, reference_words, top_n=50, lang='es',
                     zipf_max=None, extra_stop=None):
    """Data-based (DB) lexicon, equation (10): the top_n words of the positives' first-person
    sentences ranked by TF * IDF.

    reference_words: list of common words ordered by frequency (google-10000-english, or the
        NLTK Spanish stopwords). Words in it are never candidates.
    zipf_max:  also drop words more frequent than this in the general language (wordfreq Zipf
        scale). Needed in Spanish, where the NLTK list covers only function words.
    extra_stop: further words to exclude (noise lists below).

    TF is log(1 + count), as in the paper. The IDF follows the paper's definition (a word's rank
    in the reference list), but since listed words are excluded, every candidate gets the same
    IDF, log(len(reference_words)). In practice the ranking is therefore by TF alone; ties keep
    the order in which words first appear. Words with 2 letters or fewer are not candidates.
    """
    personal = ' '.join(extract_personal_phrases(t, lang=lang) for t in positive_texts)
    excluded = set(reference_words) | (set(extra_stop) if extra_stop else set())
    words = [w for w in re.findall(r'\w+', personal) if len(w) > 2 and w not in excluded]
    n_ref = len(reference_words)
    ref_set, ref_list = set(reference_words), list(reference_words)

    def idf(word):
        rank = ref_list.index(word) + 1 if word in ref_set else n_ref
        return math.log(n_ref / max(n_ref - rank + 1, 1))

    scores = {w: math.log(1 + c) * idf(w) for w, c in Counter(words).items()}
    if zipf_max is not None:
        from wordfreq import zipf_frequency
        scores = {w: s for w, s in scores.items() if zipf_frequency(w, lang) <= zipf_max}
    return sorted(scores, key=scores.get, reverse=True)[:top_n]


# Noise lists. Automatic lexicon construction fails differently in each language, and each
# list below removes one failure mode found in the error analysis.

# MentalRiskES writes emojis as words ("cara llorando de risa"), so a user who repeats an emoji
# produces dozens of spurious lexicon hits.
EMOJI_MRES = {
    'llorando', 'risa', 'riendo', 'sonriendo', 'sonrientes', 'sonriente', 'sonrisa', 'sudor',
    'frío', 'frio', 'bíceps', 'flexionado', 'rojo', 'corazón', 'corazones', 'tono', 'piel',
    'cara', 'ojos', 'jaja', 'jajaja', 'jajaj', 'jeje', 'mano', 'pulgar', 'guiñando', 'radiante',
    'asombrada', 'fruncido', 'ceño', 'calavera', 'signo', 'interrogación', 'cerrados',
    'llorosos', 'aprobación', 'arriba', 'abajo',
}

# Frequent colloquial Spanish that the Zipf filter misses (no accent marks, slang).
GENERIC_ES = {
    'mente', 'sentir', 'tambien', 'normal', 'debes', 'dias', 'pienso', 'chica', 'chicas', 'osea',
    'llevo', 'supongo', 'cuerpo', 'meta', 'bajar', 'ejercicio', 'ejercicios', 'trato', 'pase',
    'rato', 'deje', 'sientes', 'hice', 'loco', 'enserio', 'talvez', 'aveces', 'bro', 'pareja',
}

# The \w+ tokenizer splits "didn't" into "didn" + "t"; those fragments are not in the reference
# list, get the maximum IDF and would top the DB ranking.
CONTRACTIONS_EN = {
    'didn', 'doesn', 'wasn', 'wouldn', 'isn', 'couldn', 'aren', 'shouldn', 'hadn', 'weren', 'hasn',
    'haven', 'won', 'don', 'can', 'shan', 'mustn', 'needn', 'ain', 'didnt', 'doesnt', 'wasnt',
    'isnt', 'couldnt', 'wouldnt', 'dont', 'cant',
}

# Platform markup and service names: not language about the disorder.
PLATFORM_EN = {
    'http', 'https', 'www', 'com', 'edit', 'comment', 'comments', 'sub', 'subreddit', 'reddit',
    'thread', 'post', 'posted', 'op', 'imgur', 'gt', 'amp', 'deleted', 'removed', 'upvote',
    'downvote', 'karma', 'mod', 'mods', '100', 'anyways', 'honestly', 'haha', 'lol',
    'youtube', 'facebook', 'tumblr', 'twitter', 'instagram', 'google', 'netflix', 'spotify',
    'skyrim', 'minecraft', 'steam', 'xbox', 'playstation', 'android', 'iphone', 'windows',
    '2013', '2014', '2015', '2016', '2017',
}
NOISE_EN = CONTRACTIONS_EN | PLATFORM_EN

URL_PARTS = {'http', 'https', 'www', 'com'}   # SAD tweets contain links


def spanish_lexicon(ds, positive_texts, kb_es, stopwords_es):
    """Lexicon recipe of each Spanish corpus, applied to the training positives of one fold.

    MentalRiskES-TCA: curated KB  +  DB50, without emoji words and generic words
    MentalRiskES-Dep: DB50 without emoji words (the generic words are kept: they help here)
    SAD:              DB50 without URL fragments
    """
    def db50(extra):
        return build_db_lexicon(positive_texts, stopwords_es, top_n=50, lang='es',
                                zipf_max=5.0, extra_stop=extra)
    if ds == 'mentalriskes_tca':
        excluded = EMOJI_MRES | GENERIC_ES
        return sorted((set(kb_es) | set(db50(excluded))) - excluded)
    if ds == 'mentalriskes_dep':
        return db50(EMOJI_MRES)
    if ds == 'sad':
        return db50(URL_PARTS)
    raise ValueError(f'no Spanish recipe for {ds}')


def english_lexicon(ds, positive_texts, kb_en, google_10k):
    """Lexicon recipe of each English corpus, applied to its official training positives.

    DB150 over the positives' first-person sentences (google-10000-english for the IDF,
    Zipf <= 5.0, noise lists excluded). Anorexia corpora add the curated KB; there is no
    English depression KB.
    """
    db = build_db_lexicon(positive_texts, google_10k, top_n=150, lang='en',
                          zipf_max=5.0, extra_stop=NOISE_EN)
    return sorted(set(kb_en) | set(db)) if CORPORA[ds]['disorder'] == 'anorexia' else sorted(db)


def spanish_stopwords():
    """NLTK Spanish stopwords, in NLTK's order (the order defines the IDF)."""
    import nltk
    nltk.download('stopwords', quiet=True)
    from nltk.corpus import stopwords
    return stopwords.words('spanish')


def google_10k(lexicon_dir):
    """google-10000-english (the paper's IDF reference list), downloaded once."""
    path = f'{lexicon_dir}/google-10000-english.txt'
    if not os.path.exists(path):
        import urllib.request
        urllib.request.urlretrieve('https://raw.githubusercontent.com/first20hours/'
                                   'google-10000-english/master/google-10000-english.txt', path)
    return [line.strip() for line in open(path) if line.strip()]


def load_lexicon(path):
    """One term per line, lowercased."""
    return [line.strip().lower() for line in open(path, encoding='utf-8') if line.strip()]


def save_lexicon(terms, path):
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(terms) + '\n')


# =============================================================================================
# 3. Project folders
# =============================================================================================

class Paths:
    """Folder layout under BASE (the repository root, e.g. a clone in Google Drive).

    The folder names are in Spanish because they are the ones used during the thesis.
    """

    def __init__(self, base):
        self.base = base
        self.data = f'{base}/data'                          # corpora (not in the repository)
        self.lexicons = f'{base}/lexicones'
        self.frozen = f'{self.lexicons}/frozen'             # the lexicons used in the thesis
        self.cache = f'{base}/cache'                        # embeddings and per-run scores
        self.results_dir = f'{base}/resultados'
        self.results = f'{self.results_dir}/resultados.json'
        self.tables = f'{self.results_dir}/tablas_tesis'
        self.replication = f'{base}/replicacion'
        for folder in [self.frozen, self.cache, self.results_dir]:
            os.makedirs(folder, exist_ok=True)


# =============================================================================================
# 4. Corpora
# =============================================================================================

# The seven corpora, in the order of the thesis tables. disorder and name are output labels.
CORPORA = {
    'mentalriskes_tca': dict(lang='ES', disorder='anorexia', name='MentalRiskES-TCA'),
    'sad':              dict(lang='ES', disorder='anorexia', name='SAD'),
    'mentalriskes_dep': dict(lang='ES', disorder='depresión', name='MentalRiskES-Dep'),
    'erisk_anx2018':    dict(lang='EN', disorder='anorexia', name='eRisk Anx2018'),
    'erisk_anx2019':    dict(lang='EN', disorder='anorexia', name='eRisk Anx2019'),
    'erisk_dep2017':    dict(lang='EN', disorder='depresión', name='eRisk Dep2017'),
    'erisk_dep2018':    dict(lang='EN', disorder='depresión', name='eRisk Dep2018'),
}


def erisk_paths(data_dir):
    """Folders and label files of each eRisk collection (tr/trl = train, te/tel = test).

    Label file names are not consistent across years (underscores vs hyphens).
    Anx2019 and Dep2018 train on their OFFICIAL training sets: all of eRisk 2018 (train + test)
    and all of eRisk 2017 (train + test). For Anx2019 they are read from the Anx2018 folders,
    because the copy inside eRisk2019_T1 is missing the 20 positive users of the 2018 train.
    """
    e = f'{data_dir}/erisk'
    anx18 = f'{e}/2018/task 2 - anorexia'
    dep18 = f'{e}/2018/task 1 - depression (test split, train split is 2017 data)'
    return {
        'erisk_dep2017': dict(tr=f'{e}/2017/train', trl=f'{e}/2017/train/risk_golden_truth.txt',
                              te=f'{e}/2017/test', tel=f'{e}/2017/test/test_golden_truth.txt'),
        'erisk_anx2018': dict(tr=f'{anx18}/train', trl=f'{anx18}/train/risk_golden_truth.txt',
                              te=f'{anx18}/test', tel=f'{anx18}/test/risk-golden-truth-test.txt'),
        'erisk_anx2019': dict(tr=anx18,
                              trl=[f'{anx18}/train/risk_golden_truth.txt',
                                   f'{anx18}/test/risk-golden-truth-test.txt'],
                              te=f'{e}/eRisk2019_T1/test data - T1',
                              tel=f'{e}/eRisk2019_T1/test data - T1/T1_erisk_golden_truth.txt'),
        'erisk_dep2018': dict(tr=f'{e}/2017',
                              trl=[f'{e}/2017/train/risk_golden_truth.txt',
                                   f'{e}/2017/test/test_golden_truth.txt'],
                              te=dep18, tel=f'{dep18}/risk-golden-truth-test.txt'),
    }


MENTALRISK_FILES = {
    'mentalriskes_tca': dict(csv='eating_disorders_messages.csv',
                             gold=['task1_gold_a_train.txt', 'task1_gold_a.txt']),
    'mentalriskes_dep': dict(csv='depression_messages.csv',
                             gold=['task2_gold_a_train.txt', 'task2_gold_a.txt']),
}
SAD_FILE = 'sad/Spanish_anorexia_dataset_SAD.csv'


def load_corpus(ds, data_dir, verbose=False):
    """Spanish corpora: (ids, texts, labels). English corpora: the dict of build_erisk_dataset."""
    if ds in MENTALRISK_FILES:
        f = MENTALRISK_FILES[ds]
        return load_mentalriskes(f'{data_dir}/mentalriskes/{f["csv"]}',
                                 [f'{data_dir}/mentalriskes/{x}' for x in f['gold']], verbose=verbose)
    if ds == 'sad':
        texts, y = load_sad(f'{data_dir}/{SAD_FILE}', verbose=verbose)
        return [f'tweet{i}' for i in range(len(texts))], texts, y
    p = erisk_paths(data_dir)[ds]
    return build_erisk_dataset(p['tr'], p['trl'], p['te'], p['tel'], verbose=verbose)


def _parse_erisk_xml(content):
    """<INDIVIDUAL><ID/><WRITING><TITLE/><DATE/><INFO/><TEXT/></WRITING>...</INDIVIDUAL>
    -> (user id, the TEXT of all writings joined)."""
    root = ET.fromstring(content)
    uid_el = root.find('ID')
    uid = uid_el.text.strip() if uid_el is not None and uid_el.text else None
    parts = [w.find('TEXT').text.strip() for w in root.findall('WRITING')
             if w.find('TEXT') is not None and w.find('TEXT').text and w.find('TEXT').text.strip()]
    return uid, ' '.join(parts)


def load_erisk_folder(root_dir, verbose=False):
    """Every .xml under root_dir (loose or inside .zip files), joined per user.

    eRisk splits each user's history into chunks; the chunks are concatenated in file order.
    Malformed files (e.g. sync-conflict copies) are skipped.
    """
    docs, n_xml = {}, 0

    def add(content):
        nonlocal n_xml
        uid, text = _parse_erisk_xml(content)
        if uid:
            docs[uid] = docs.get(uid, '') + ' ' + text
            n_xml += 1

    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            try:
                if fn.lower().endswith('.xml'):
                    with open(fp, 'rb') as fh:
                        add(fh.read())
                elif fn.lower().endswith('.zip'):
                    with zipfile.ZipFile(fp) as z:
                        for inner in z.namelist():
                            if inner.lower().endswith('.xml'):
                                add(z.read(inner))
            except Exception as e:
                if verbose:
                    print(f'  [omitido] {fn}: {e}')
    if verbose:
        print(f'  {root_dir}: {n_xml} XML -> {len(docs)} usuarios')
    return {k: v.strip() for k, v in docs.items()}


def load_erisk_labels(path):
    """Golden-truth file(s): one 'user_id label' per line. Accepts one path or a list."""
    if isinstance(path, (list, tuple)):
        labels = {}
        for p in path:
            labels.update(load_erisk_labels(p))
        return labels
    labels = {}
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            parts = line.strip().replace(',', ' ').split()
            if len(parts) >= 2:
                try:
                    labels[parts[0]] = int(parts[-1])
                except ValueError:
                    continue                                  # header line
    return labels


def build_erisk_dataset(train_dir, train_labels, test_dir, test_labels, verbose=False):
    """Train and test users with their texts and labels, aligned by user id (sorted).

    Users without a label or without text are left out and counted, so that none is lost silently.
    """
    def align(docs, labels, name):
        ids = sorted(set(docs) & set(labels))
        if verbose:
            print(f'  [{name}] {len(ids)} alineados | sin etiqueta: {len(set(docs) - set(labels))} '
                  f'| sin texto: {len(set(labels) - set(docs))}')
        return ids, [docs[i] for i in ids], np.array([labels[i] for i in ids])

    tr_ids, tr_texts, tr_y = align(load_erisk_folder(train_dir, verbose),
                                   load_erisk_labels(train_labels), 'train')
    te_ids, te_texts, te_y = align(load_erisk_folder(test_dir, verbose),
                                   load_erisk_labels(test_labels), 'test')
    if verbose:
        print(f'  TRAIN: {len(tr_y)} ({tr_y.sum()} pos) | TEST: {len(te_y)} ({te_y.sum()} pos)')
    return {'train_ids': tr_ids, 'train_texts': tr_texts, 'train_y': tr_y,
            'test_ids': te_ids, 'test_texts': te_texts, 'test_y': te_y}


def load_mentalriskes(csv_path, gold_paths, id_col='Patient ID', msg_col='Message', verbose=False):
    """MentalRiskES: messages CSV (Patient ID, Message, Date) + gold files ('Subject,label').

    Messages are joined per user. The whole corpus (train + test gold) is returned because the
    official test split is tiny (10 users); the notebooks evaluate it with 5-fold CV.
    """
    import pandas as pd
    df = pd.read_csv(csv_path)
    labels = {}
    for gp in (gold_paths if isinstance(gold_paths, (list, tuple)) else [gold_paths]):
        gold = pd.read_csv(gp)
        gold.columns = [c.strip() for c in gold.columns]
        user_col = [c for c in gold.columns if c.lower().startswith('subject')][0]
        label_col = [c for c in gold.columns if c.lower().startswith('label')][0]
        for _, row in gold.iterrows():
            labels[str(row[user_col]).strip()] = int(row[label_col])
    joined = df.groupby(id_col)[msg_col].apply(lambda s: ' '.join(str(x) for x in s)).to_dict()
    ids = sorted(set(joined) & set(labels))
    y = np.array([labels[i] for i in ids])
    if verbose:
        print(f'  MentalRiskES: {len(df)} mensajes -> {len(joined)} usuarios; '
              f'con etiqueta: {len(ids)} ({y.sum()} pos)')
    return ids, [joined[i] for i in ids], y


def load_sad(csv_path, verbose=False):
    """SAD (López-Úbeda et al., 2019): one tweet per row (text, label). No user ids, so each
    tweet is a document."""
    import pandas as pd
    df = pd.read_csv(csv_path).dropna(subset=['text', 'label'])
    texts, y = df['text'].astype(str).tolist(), df['label'].astype(int).values
    if verbose:
        print(f'  SAD: {len(texts)} tweets ({y.sum()} pos)')
    return texts, y


# =============================================================================================
# 5. Embeddings
# =============================================================================================

MODELS = {
    'beto': 'dccuchile/bert-base-spanish-wwm-cased',          # user level, Spanish
    'bert': 'bert-base-uncased',                              # user level, English
    'sbert_hiiamsid': 'hiiamsid/sentence_similarity_spanish_es',   # sentence level, Spanish
    'sbert_en': 'sentence-transformers/all-mpnet-base-v2',          # sentence level, English
}
USER_MODEL = {'ES': 'beto', 'EN': 'bert'}
SENTENCE_MODEL = {'ES': 'sbert_hiiamsid', 'EN': 'sbert_en'}

# Cache files are named <corpus>_<model>_<level>.npy. The level names are the Spanish words
# used when the caches were created; changing them would orphan the existing caches.
USER_LEVEL, SENTENCE_LEVEL = 'usuario', 'frase'


def embed_transformer(texts, model_name, batch_size=16, max_length=512):
    """Mean of the last 4 hidden layers over the (non-padding) tokens; texts truncated to
    max_length tokens."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer([str(t) for t in texts[i:i + batch_size]], padding=True,
                            truncation=True, max_length=max_length, return_tensors='pt').to(device)
            hidden = torch.stack(model(**enc).hidden_states[-4:]).mean(0)
            mask = enc['attention_mask'].unsqueeze(-1).float()
            out.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).cpu().numpy())
    return np.vstack(out)


def embed_sbert(texts, model_name, batch_size=32):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name).encode([str(t) for t in texts], batch_size=batch_size,
                                                  show_progress_bar=True, convert_to_numpy=True)


def embeddings(ds, texts, model, level, cache_dir):
    """Embeddings of `texts`, read from cache_dir or computed and saved there.

    The cache name does not include the number of texts: if the loaded data change, move the
    old cache out of cache_dir first (NB4 checks the row counts).
    """
    path = f'{cache_dir}/{ds}_{model}_{level}.npy'
    if os.path.exists(path):
        return np.load(path)
    print(f'  calculando embeddings {model} para {ds} ({len(texts)} textos)...')
    embed = embed_sbert if model.startswith('sbert') else embed_transformer
    X = embed(texts, MODELS[model])
    np.save(path, X)
    return X


def sentence_embeddings(ds, sentences, lang, cache_dir):
    """Sentence-level embeddings, cached. A cache whose row count does not match `sentences`
    is moved to cache_dir/_respaldo/ and recomputed (on GPU when there are many sentences)."""
    model = SENTENCE_MODEL[lang]
    path = f'{cache_dir}/{ds}_{model}_{SENTENCE_LEVEL}.npy'
    if os.path.exists(path):
        X = np.load(path, mmap_mode='r')
        if X.shape[0] == len(sentences):
            return np.array(X, dtype=np.float32), model, 'caché'
    if len(sentences) > 20000:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(f'{len(sentences)} oraciones sin caché: activa la GPU '
                               '(Entorno de ejecución > Cambiar tipo de entorno) y vuelve a correr')
    if os.path.exists(path):                     # stale cache: keep a backup, then recompute
        os.makedirs(f'{cache_dir}/_respaldo', exist_ok=True)
        shutil.move(path, f'{cache_dir}/_respaldo/{ds}_{model}_{SENTENCE_LEVEL}_anterior.npy')
    X = embeddings(ds, sentences, model, SENTENCE_LEVEL, cache_dir)
    return np.asarray(X, dtype=np.float32), model, 'calculado'


# =============================================================================================
# 6. Evaluation protocol
# =============================================================================================

@dataclass
class UserData:
    """One corpus at user level, ready for the experiments.

    texts, y and X (user embeddings) are aligned. `splits` is a list of (train, test) index
    arrays: the 5 folds of a stratified CV in Spanish, or the single official split in English
    (English test users with an empty history are excluded). `lexicon(train_positives)` gives the
    lexicon for one split: rebuilt from that split's training positives in Spanish, the frozen
    file in English (it was built from the official training positives).
    """
    ds: str
    lang: str
    ids: list
    texts: list
    y: np.ndarray
    X: np.ndarray
    splits: list
    kb_es: list = None
    stopwords_es: list = None
    frozen_lexicon: list = None

    def lexicon(self, train_positives):
        if self.lang == 'ES':
            return spanish_lexicon(self.ds, [self.texts[i] for i in train_positives],
                                   self.kb_es, self.stopwords_es)
        return self.frozen_lexicon

    def texts_at(self, idx):
        return [self.texts[i] for i in idx]


def load_user_data(ds, paths, n_folds=5):
    """Corpus + user embeddings + splits, following the thesis protocol (see UserData)."""
    lang = CORPORA[ds]['lang']
    model = USER_MODEL[lang]
    if lang == 'ES':
        ids, texts, y = load_corpus(ds, paths.data)
        y = np.asarray(y)
        X = np.asarray(embeddings(ds, texts, model, USER_LEVEL, paths.cache))
        folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
        return UserData(ds, lang, list(ids), list(texts), y, X, list(folds.split(X, y)),
                        kb_es=load_lexicon(f'{paths.frozen}/es_kb_curado.txt'),
                        stopwords_es=spanish_stopwords())
    d = load_corpus(ds, paths.data)
    texts = d['train_texts'] + d['test_texts']
    y = np.concatenate([d['train_y'], d['test_y']])
    X = np.asarray(embeddings(ds, texts, model, USER_LEVEL, paths.cache))
    n_train = len(d['train_ids'])
    test = [n_train + i for i, t in enumerate(d['test_texts']) if re.findall(r'\w+', t)]
    return UserData(ds, lang, list(d['train_ids']) + list(d['test_ids']), texts, y, X,
                    [(np.arange(n_train), np.array(test))],
                    frozen_lexicon=load_lexicon(f'{paths.frozen}/en_{ds}_final.txt'))


def first_person_sentences(texts, lang, min_words):
    """Every first-person sentence of every text, and the index of the text it comes from."""
    sentences, owner = [], []
    for i, text in enumerate(texts):
        for s in extract_personal_phrases(text, lang=lang.lower(), as_list=True, min_words=min_words):
            sentences.append(s)
            owner.append(i)
    return sentences, np.array(owner, dtype=int)


# =============================================================================================
# 7. Statistics and results file
# =============================================================================================

def trivial_f1(n, n_pos):
    """F1 of the classifier that labels every user positive: precision = n_pos / n, recall = 1."""
    return 2 * n_pos / (n + n_pos)


def paired_bootstrap_auc(y, scores, pairs, n_boot=2000, seed=SEED):
    """Stratified paired bootstrap of AUC differences.

    Each resample draws positives and negatives separately (with replacement), keeping the class
    balance, and the SAME resample is used for both scores of a pair. Returns, for each pair
    (a, b): (observed AUC(a) - AUC(b), 2.5th percentile, 97.5th percentile).
    """
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    diffs = {p: np.empty(n_boot) for p in pairs}
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        auc = {k: roc_auc_score(y[idx], v[idx]) for k, v in scores.items()}
        for a, c in pairs:
            diffs[(a, c)][b] = auc[a] - auc[c]
    out = {}
    for (a, c), v in diffs.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[(a, c)] = (roc_auc_score(y, scores[a]) - roc_auc_score(y, scores[c]), lo, hi)
    return out


def format_diff(t):
    """(difference, low, high) -> '+0.022 [-0.016, +0.060]', with ' *' when the interval excludes 0."""
    obs, lo, hi = t
    return f'{obs:+.3f} [{lo:+.3f}, {hi:+.3f}]' + (' *' if lo > 0 or hi < 0 else '')


def load_results(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def save_result(path, key, payload):
    """Add or replace one entry of the results file (a JSON object keyed by 'objetivoN|corpus')."""
    data = load_results(path)
    data[key] = payload
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(data, fh, indent=2, default=float)

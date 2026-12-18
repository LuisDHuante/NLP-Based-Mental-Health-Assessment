"""
gsc_lib.py — Librería compartida del proyecto gSC (tesis LTIC, ENES Morelia, UNAM).

Núcleo del método gSC (Aguilera et al., 2021) + cargadores de datos + evaluación.
Todas las notebooks importan de aquí para evitar duplicar el método.

Uso en Colab:
    from google.colab import drive; drive.mount('/content/drive')
    import sys; sys.path.append('/content/drive/MyDrive/tesis/lib')
    import gsc_lib as g

Fórmulas del paper (Aguilera et al. 2021, Applied Intelligence 51:6088-6103):
    (9)  mass(d)       = (1 + Σ_{w∈L} f(w,d)) / (1 + |d|)
    (1)  strength(u,i) = m(u)·m(i) / dist(u,i)²,   dist = 1 - cos(u,i)
    (6)  S_trg(u)      = (1/N) Σ_i strength(u, xi)
    (7)  S_ref(X)      = (1/(N(N-1))) Σ_{i≠j} strength(xi, xj)
    (8)  class(u)      = 1 si S_trg(u)/S_ref(X) >= β
    (10) rel(w)        = TF(w) · IDF(w)     [para el lexicón DB]

Hallazgos incorporados a esta librería:
  · Los documentos vacíos reciben masa 0 (con la fórmula original recibirían 1,
    el máximo posible, y se clasificarían como positivos con máxima confianza).
  · La construcción automática del lexicón falla de modo distinto en cada idioma:
    emojis transcritos en español, fragmentos de contracciones y vocabulario de
    plataforma en inglés. Ver EMOJI_MRES, CONTRACCIONES_EN, PLATAFORMA_EN.
  · Los lexicones deben congelarse a disco: si se reconstruyen en cada ejecución,
    los resultados dejan de ser reproducibles.
  · Protocolo: validación cruzada en español (la partición oficial tiene 10
    sujetos de prueba) y partición oficial en inglés (320-815 sujetos).
"""

import os, re, math, zipfile, io, json
import numpy as np
import xml.etree.ElementTree as ET
from collections import Counter
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

# =============================================================================
# 1. NÚCLEO gSC  (vectorizado — equivalente a la implementación canónica v5.0)
# =============================================================================

MIN_DIST = 1e-3      # evita explosión numérica cuando cos ≈ 1 (no documentado en el paper)
MAX_STRENGTH = 1e6


def _normalize(X):
    X = np.asarray(X, dtype=np.float64)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1e-12
    return X / n


def calculate_mass(text, lexicon, boost=1.0, kb_terms=None):
    """
    Fórmula (9): mass(d) = (1 + Σ_{w∈L} f(w,d)) / (1 + |d|)

    boost/kb_terms: opcional, multiplica la cuenta de términos del KB (por defecto 1.0 = sin boost).
    """
    words = re.findall(r'\w+', str(text).lower())
    if not words:
        # Un documento vacío recibiría masa (1+0)/(1+0)=1, el máximo posible, y se
        # clasificaría como positivo con la máxima confianza. Se devuelve 0.
        return 0.0
    lex = set(lexicon)
    cnt = Counter(words)
    total = 0.0
    for w, c in cnt.items():
        if w in lex:
            if kb_terms and boost != 1.0 and w in kb_terms:
                total += c * boost
            else:
                total += c
    return (1.0 + total) / (1.0 + len(words))


def masses_for(texts, lexicon, boost=1.0, kb_terms=None):
    return np.array([calculate_mass(t, lexicon, boost, kb_terms) for t in texts])


def compute_S_ref(X_train, m_train, min_dist=MIN_DIST, max_s=MAX_STRENGTH):
    """Fórmula (7). Vectorizado: equivalente al doble loop de la v5.0."""
    N = len(X_train)
    if N < 2:
        return 1e-10
    Xr = _normalize(X_train)
    cos = np.clip(Xr @ Xr.T, -1, 1)
    dist = np.maximum(1 - cos, min_dist)
    S = np.minimum(np.outer(m_train, m_train) / dist**2, max_s)
    np.fill_diagonal(S, 0.0)
    return S.sum() / (N * (N - 1))


def compute_ratios(X_test, X_train, m_test, m_train, S_ref,
                   min_dist=MIN_DIST, max_s=MAX_STRENGTH):
    """
    Fórmula (6) y (8): devuelve el vector de ratios S_trg/S_ref para cada caso de test.
    Clasificación: (ratios >= beta).astype(int)
    """
    if S_ref <= 0 or len(X_train) == 0:
        return np.zeros(len(X_test))
    Xt, Xr = _normalize(X_test), _normalize(X_train)
    cos = np.clip(Xt @ Xr.T, -1, 1)
    dist = np.maximum(1 - cos, min_dist)
    S = np.minimum(np.outer(m_test, m_train) / dist**2, max_s)
    S_trg = S.mean(axis=1)
    return S_trg / S_ref


def classify(ratios, beta):
    return (np.asarray(ratios) >= beta).astype(int)


def find_best_beta(ratios_val, y_val, beta_range=None):
    """Busca el β que maximiza F1 en validación. NUNCA tocar el test."""
    if beta_range is None:
        beta_range = np.arange(0.05, 3.05, 0.05)
    best_beta, best_f1 = 0.5, -1.0
    for b in beta_range:
        f1 = f1_score(y_val, classify(ratios_val, b), zero_division=0)
        if f1 > best_f1:
            best_f1, best_beta = f1, float(b)
    return best_beta, best_f1


# =============================================================================
# 2. LEXICONES
# =============================================================================

FIRST_PERSON_ES = {'yo', 'mi', 'me', 'mí', 'mis', 'conmigo', 'mío', 'mía', 'míos', 'mías'}
FIRST_PERSON_EN = {'i', 'my', 'me', 'mine', 'myself'}


def extract_personal_phrases(text, lang='es', as_list=False, min_words=1):
    """
    Oraciones con pronombre de 1ª persona singular (definición del paper, footnote 5).
    as_list=True -> lista de oraciones (nivel frase). False -> string concatenado.
    """
    pron = FIRST_PERSON_ES if lang == 'es' else FIRST_PERSON_EN
    sentences = re.split(r'[.!?\n]', str(text).lower())
    keep = []
    for s in sentences:
        toks = re.findall(r'\w+', s)
        if len(toks) >= min_words and (set(toks) & pron):
            keep.append(s.strip())
    return keep if as_list else ' '.join(keep)


def build_db_lexicon(positive_texts, stop_words, top_n=50, lang='es',
                     zipf_max=None, extra_stop=None):
    """
    Fórmula (10): rel(w) = TF(w)·IDF(w) sobre las frases personales de los positivos.
    TF = log(1+f)  (el paper; ojo: la v5.0 usaba 1+log(1+f) — se corrige aquí)
    IDF penaliza según el ranking en la lista de referencia de palabras comunes.

    stop_words: lista ORDENADA por frecuencia (ej. google-10000-english o lista es).
                El orden importa: define el IDF.

    zipf_max:  si se da (ej. 4.5), descarta además las palabras demasiado frecuentes en el
               idioma general vía wordfreq. NECESARIO en español: las stopwords de NLTK solo
               cubren palabras función (de, la, que) y dejan pasar vocabulario coloquial
               frecuente (cara, bien, siento, gracias) que contamina el DB — el mismo bug
               que en inglés causaba el DB contaminado con NLTK.
    extra_stop: conjunto adicional de palabras a excluir.
    """
    personal = ' '.join(extract_personal_phrases(t, lang=lang) for t in positive_texts)
    sw_set = set(stop_words) | (set(extra_stop) if extra_stop else set())
    words = [w for w in re.findall(r'\w+', personal) if len(w) > 2 and w not in sw_set]
    tf = Counter(words)
    n_stops = len(stop_words)
    common = list(stop_words)

    def idf(w):
        rank = common.index(w) + 1 if w in set(stop_words) else n_stops
        return math.log(n_stops / max(n_stops - rank + 1, 1))

    scores = {w: math.log(1 + c) * idf(w) for w, c in tf.items()}

    if zipf_max is not None:
        from wordfreq import zipf_frequency
        scores = {w: s for w, s in scores.items()
                  if zipf_frequency(w, lang) <= zipf_max}

    return sorted(scores, key=scores.get, reverse=True)[:top_n]


# Ruido detectado en lexicon1irazu (traducción automática del KB inglés):
# armas, marcas, códigos de producto y nombres propios sin relación con TCA.
RUIDO_KB_ES = {
    "'95", '2.5l', '40', 'airsoft', 'antigatos', 'bosque', 'carillón de viento', 'cj7',
    'dunk', 'dunlap', 'estela', 'eurotrash', 'fuerza del viento', 'g36c', 'm-81',
    'mary-kate', 'medicannabis', 'myspace', 'narcoleptia', 'pasgt', 'saiga', 'socom',
    'sophomore', 'spcba', 'stgw', 'translocador', 'tri-x', 'trump', 'ultrawide',
    'usa-oh', 'usgi', 'wellesley', 'yjs', 'url', 'texted', 'im', 'll', 'don', 've',
    'use', 'usado', 'ritalin', 'maudsley', 'michaella', 'kaylearia', 'dblaise',
    'loganfobia', 'taylarexia', 'vannarexia', 'hiltonitis', 'chune',
}


def clean_lexicon_es(terms, zipf_max=5.0, noise=None, verbose=True):
    """
    Limpieza reproducible del KB español:
      1. deduplica
      2. quita ruido explícito (lista documentada)
      3. quita términos demasiado frecuentes en español general (wordfreq Zipf > zipf_max)

    zipf_max=5.0 quita palabras función y vocabulario genérico, conserva jerga de dominio.
    Devuelve (limpio, reporte_dict).
    """
    from wordfreq import zipf_frequency
    noise = RUIDO_KB_ES if noise is None else noise
    uniq = sorted(set(t.strip().lower() for t in terms if t.strip()))
    out, rm_noise, rm_freq = [], [], []
    for t in uniq:
        if t in noise:
            rm_noise.append(t); continue
        # El filtro de frecuencia solo aplica a términos de UNA palabra.
        # Las expresiones multipalabra ("bajo peso", "atracón/purga") son inherentemente
        # más específicas y se conservan aunque sus componentes sean comunes.
        if len(t.split()) > 1 or re.search(r'[-/]', t):
            out.append(t); continue
        z = zipf_frequency(t, 'es')
        if z > zipf_max:
            rm_freq.append((t, round(z, 2))); continue
        out.append(t)
    rep = {'original': len(terms), 'unicos': len(uniq), 'limpio': len(out),
           'quitados_ruido': rm_noise, 'quitados_frecuencia': rm_freq}
    if verbose:
        print(f"Lexicón: {len(terms)} líneas -> {len(uniq)} únicos -> {len(out)} limpios")
        print(f"  quitados por ruido      : {len(rm_noise)}")
        print(f"  quitados por frecuencia : {len(rm_freq)}  (Zipf > {zipf_max})")
    return out, rep


def load_lexicon(path):
    return [l.strip().lower() for l in open(path, encoding='utf-8') if l.strip()]


def save_lexicon(terms, path):
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(terms) + '\n')
    print(f"guardado: {path}  ({len(terms)} términos)")


# =============================================================================
# 3. CARGADORES DE DATOS
# =============================================================================

def _parse_erisk_xml(content, include_title=False):
    """<INDIVIDUAL><ID>..</ID><WRITING><TITLE/><DATE/><INFO/><TEXT/></WRITING>..."""
    root = ET.fromstring(content)
    uid_el = root.find('ID')
    uid = uid_el.text.strip() if uid_el is not None and uid_el.text else None
    parts = []
    for w in root.findall('WRITING'):
        if include_title:
            t = w.find('TITLE')
            if t is not None and t.text and t.text.strip():
                parts.append(t.text.strip())
        x = w.find('TEXT')
        if x is not None and x.text and x.text.strip():
            parts.append(x.text.strip())
    return uid, ' '.join(parts)


def load_erisk_folder(root_dir, include_title=False, verbose=True):
    """
    Recorre recursivamente root_dir, lee TODOS los .xml (sueltos o dentro de .zip)
    y concatena los chunks por sujeto.
    Devuelve dict {subject_id: texto_completo}
    """
    docs = {}
    n_xml = 0
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            if fn.lower().endswith('.xml'):
                try:
                    with open(fp, 'rb') as fh:
                        uid, txt = _parse_erisk_xml(fh.read(), include_title)
                    if uid:
                        docs[uid] = docs.get(uid, '') + ' ' + txt
                        n_xml += 1
                except Exception as e:
                    if verbose: print(f"  [skip] {fn}: {e}")
            elif fn.lower().endswith('.zip'):
                try:
                    with zipfile.ZipFile(fp) as z:
                        for inner in z.namelist():
                            if inner.lower().endswith('.xml'):
                                uid, txt = _parse_erisk_xml(z.read(inner), include_title)
                                if uid:
                                    docs[uid] = docs.get(uid, '') + ' ' + txt
                                    n_xml += 1
                except Exception as e:
                    if verbose: print(f"  [skip zip] {fn}: {e}")
    if verbose:
        print(f"  {root_dir}: {n_xml} XML -> {len(docs)} sujetos")
    return {k: v.strip() for k, v in docs.items()}


def load_erisk_labels(path):
    """
    Golden truth de eRisk: 'train_subject669 1' (separado por espacios/tab).
    Acepta una ruta o una lista de rutas (Anx2019 necesita dos: su carpeta de
    entrenamiento contiene el train Y el test de 2018).
    """
    if isinstance(path, (list, tuple)):
        out = {}
        for pth in path:
            out.update(load_erisk_labels(pth))
        return out
    labels = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(',', ' ').split()
            if len(parts) >= 2:
                try:
                    labels[parts[0]] = int(parts[-1])
                except ValueError:
                    continue   # encabezado
    return labels


def build_erisk_dataset(train_dir, train_labels, test_dir, test_labels,
                        include_title=False, verbose=True):
    """
    Devuelve dict con textos y etiquetas de train/test alineados.
    Reporta sujetos sin etiqueta (para no perderlos en silencio, como el bug de v5.x).
    """
    tr_docs = load_erisk_folder(train_dir, include_title, verbose)
    te_docs = load_erisk_folder(test_dir, include_title, verbose)
    tr_lab = load_erisk_labels(train_labels)
    te_lab = load_erisk_labels(test_labels)

    def align(docs, labs, name):
        ids = sorted(set(docs) & set(labs))
        faltan_lab = sorted(set(docs) - set(labs))
        faltan_doc = sorted(set(labs) - set(docs))
        if verbose:
            print(f"  [{name}] {len(ids)} alineados | sin etiqueta: {len(faltan_lab)} | sin texto: {len(faltan_doc)}")
        return ids, [docs[i] for i in ids], np.array([labs[i] for i in ids])

    tr_ids, tr_texts, tr_y = align(tr_docs, tr_lab, 'train')
    te_ids, te_texts, te_y = align(te_docs, te_lab, 'test')
    if verbose:
        print(f"  TRAIN: {len(tr_y)} ({tr_y.sum()} pos) | TEST: {len(te_y)} ({te_y.sum()} pos)")
    return {'train_ids': tr_ids, 'train_texts': tr_texts, 'train_y': tr_y,
            'test_ids': te_ids, 'test_texts': te_texts, 'test_y': te_y}


def load_mentalriskes(csv_path, gold_paths, id_col='Patient ID', msg_col='Message',
                      verbose=True):
    """
    MentalRiskES: CSV con (Patient ID, Message, Date) + gold 'Subject,label' (con encabezado).
    Agrega los mensajes por sujeto. Devuelve (ids, textos, y).

    NOTA: el split oficial de test puede ser muy pequeño (p.ej. 10 sujetos en depresión).
    Por eso se devuelve el corpus COMPLETO y se recomienda evaluar con CV 5-fold.
    """
    import pandas as pd
    df = pd.read_csv(csv_path)
    labels = {}
    for gp in (gold_paths if isinstance(gold_paths, (list, tuple)) else [gold_paths]):
        gdf = pd.read_csv(gp)
        gdf.columns = [c.strip() for c in gdf.columns]
        sub_c = [c for c in gdf.columns if c.lower().startswith('subject')][0]
        lab_c = [c for c in gdf.columns if c.lower().startswith('label')][0]
        for _, r in gdf.iterrows():
            labels[str(r[sub_c]).strip()] = int(r[lab_c])
    agg = (df.groupby(id_col)[msg_col]
             .apply(lambda s: ' '.join(str(x) for x in s))
             .to_dict())
    ids = sorted(set(agg) & set(labels))
    sin_lab = sorted(set(agg) - set(labels))
    texts = [agg[i] for i in ids]
    y = np.array([labels[i] for i in ids])
    if verbose:
        print(f"  MentalRiskES: {len(df)} mensajes -> {len(agg)} sujetos")
        print(f"  alineados con gold: {len(ids)} ({y.sum()} pos / {len(y)-y.sum()} neg)"
              + (f" | sin etiqueta: {len(sin_lab)}" if sin_lab else ""))
    return ids, texts, y


def load_sad(csv_path, verbose=True):
    """
    SAD (López-Úbeda et al. 2019): CSV con columnas (text, label), nivel TWEET.
    No tiene ID de usuario -> cada tweet es un documento; sin agregación por usuario.
    """
    import pandas as pd
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['text', 'label'])
    texts = df['text'].astype(str).tolist()
    y = df['label'].astype(int).values
    if verbose:
        print(f"  SAD: {len(texts)} tweets ({y.sum()} pos / {len(y)-y.sum()} neg)")
    return texts, y


# =============================================================================
# 4. EMBEDDINGS
# =============================================================================

def embed_transformer(texts, model_name, batch_size=16, max_length=512,
                      pooling='mean_last4', device=None, verbose=True):
    """
    BETO / BERT / MentalBERT. pooling='mean_last4' (recomendado) | 'cls'
    Replica la configuración de la notebook canónica gSC_BERT_Anx2018_v2.
    """
    import torch
    from transformers import AutoTokenizer, AutoModel
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [str(t) for t in texts[i:i+batch_size]]
            enc = tok(batch, padding=True, truncation=True,
                      max_length=max_length, return_tensors='pt').to(device)
            o = model(**enc)
            if pooling == 'cls':
                v = o.last_hidden_state[:, 0, :]
            else:
                hs = torch.stack(o.hidden_states[-4:]).mean(0)     # media últimas 4 capas
                mask = enc['attention_mask'].unsqueeze(-1).float()
                v = (hs * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(v.cpu().numpy())
            if verbose and (i // batch_size) % 20 == 0:
                print(f"    {min(i+batch_size, len(texts))}/{len(texts)}", end='\r')
    if verbose: print()
    return np.vstack(out)


def embed_sbert(texts, model_name, batch_size=32, verbose=True):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name)
    return m.encode([str(t) for t in texts], batch_size=batch_size,
                    show_progress_bar=verbose, convert_to_numpy=True)


def cache_embeddings(path, fn, *args, **kwargs):
    """Calcula o recupera de disco. Indispensable para no perder trabajo si Colab se cae."""
    if os.path.exists(path):
        print(f"  [cache] {path}")
        return np.load(path)
    X = fn(*args, **kwargs)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, X)
    print(f"  [guardado] {path}  shape={X.shape}")
    return X


# =============================================================================
# 5. EVALUACIÓN
# =============================================================================

def metrics(y_true, y_pred, ratios=None):
    r = {'f1': f1_score(y_true, y_pred, zero_division=0),
         'precision': precision_score(y_true, y_pred, zero_division=0),
         'recall': recall_score(y_true, y_pred, zero_division=0)}
    if ratios is not None and len(set(y_true)) > 1:
        try:
            r['auc'] = roc_auc_score(y_true, ratios)
        except Exception:
            r['auc'] = float('nan')
    return r


def bootstrap_ci(y_true, ratios, beta, n_iter=2000, seed=42, alpha=0.05):
    """IC bootstrap del F1 (2000 iteraciones, como la notebook canónica de BERT)."""
    rng = np.random.default_rng(seed)
    y_true, ratios = np.asarray(y_true), np.asarray(ratios)
    n = len(y_true)
    scores = []
    for _ in range(n_iter):
        idx = rng.integers(0, n, n)
        if len(set(y_true[idx])) < 2:
            continue
        scores.append(f1_score(y_true[idx], classify(ratios[idx], beta), zero_division=0))
    if not scores:
        return (float('nan'), float('nan'))
    return (float(np.percentile(scores, 100*alpha/2)),
            float(np.percentile(scores, 100*(1-alpha/2))))


def run_gsc_cv(texts, y, X, lexicon_fn, n_splits=5, beta=0.5, optimize_beta=False,
               seed=42, mass_uniform=False, verbose=True):
    """
    Evaluación gSC con CV estratificada k-fold (metodología canónica en español).

    texts        : lista de documentos (para calcular la masa)
    y            : etiquetas
    X            : embeddings ya calculados (alineados con texts)
    lexicon_fn   : callable(textos_positivos_del_fold) -> lista de términos
                   (permite construir el DB dentro del fold, sin leakage)
    mass_uniform : True -> masa = 1 para todos (ablación: apaga el lexicón)
    optimize_beta: True -> busca β en un split interno de validación

    Devuelve dict con F1 por fold, media, desviación y los ratios/etiquetas concatenados.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    texts = list(texts)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    f1s, betas, all_ratios, all_y = [], [], [], []

    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        pos = tr[y[tr] == 1]
        if len(pos) < 2:
            continue
        texts_pos = [texts[i] for i in pos]
        lex = [] if mass_uniform else lexicon_fn(texts_pos)

        if mass_uniform:
            m_pos = np.ones(len(pos))
            m_te = np.ones(len(te))
        else:
            m_pos = masses_for(texts_pos, lex)
            m_te = masses_for([texts[i] for i in te], lex)

        S_ref = compute_S_ref(X[pos], m_pos)
        ratios_te = compute_ratios(X[te], X[pos], m_te, m_pos, S_ref)

        b = beta
        if optimize_beta:
            # Validación interna estratificada: DEBE contener ambas clases.
            # (La versión anterior usaba tr - pos, que dejaba solo negativos; la condición
            #  len(set(y[inner])) > 1 nunca se cumplía y beta se quedaba en su valor por
            #  defecto, de modo que optimize_beta=True no hacía nada.)
            from sklearn.model_selection import train_test_split
            try:
                sub_tr, sub_val = train_test_split(
                    tr, test_size=0.3, stratify=y[tr], random_state=seed)
            except ValueError:
                sub_tr, sub_val = tr, tr
            p_sub = sub_tr[y[sub_tr] == 1]
            if len(p_sub) >= 2 and len(set(y[sub_val])) > 1:
                lex_in = [] if mass_uniform else lexicon_fn([texts[i] for i in p_sub])
                m_p = np.ones(len(p_sub))   if mass_uniform else masses_for([texts[i] for i in p_sub], lex_in)
                m_v = np.ones(len(sub_val)) if mass_uniform else masses_for([texts[i] for i in sub_val], lex_in)
                S_ref_in = compute_S_ref(X[p_sub], m_p)
                r_in = compute_ratios(X[sub_val], X[p_sub], m_v, m_p, S_ref_in)
                b, _ = find_best_beta(r_in, y[sub_val])
        betas.append(b)

        f1 = f1_score(y[te], classify(ratios_te, b), zero_division=0)
        f1s.append(f1)
        all_ratios.append(ratios_te); all_y.append(y[te])
        if verbose:
            print(f"    fold {fold}: F1={f1:.3f}  β={b:.2f}  |lex|={len(lex)}  S_ref={S_ref:.3g}")

    res = {'f1_folds': f1s, 'f1_mean': float(np.mean(f1s)), 'f1_std': float(np.std(f1s)),
           'betas': betas, 'ratios': np.concatenate(all_ratios) if all_ratios else np.array([]),
           'y': np.concatenate(all_y) if all_y else np.array([])}
    if verbose:
        print(f"  >> F1 = {res['f1_mean']:.3f} ± {res['f1_std']:.3f}"
              f"  |  β medio = {np.mean(betas):.2f}")
    return res


# =============================================================================
# 3b. LISTAS DE RUIDO  (detectadas en el análisis de errores)
# =============================================================================

# Español · MentalRiskES transcribe los emojis a texto ("cara llorando de risa"),
# de modo que un usuario que repite un emoji genera decenas de coincidencias
# espurias. Causaba 28 de los 39 falsos positivos en TCA.
EMOJI_MRES = {
    'llorando','risa','riendo','sonriendo','sonrientes','sonriente','sonrisa','sudor',
    'frío','frio','bíceps','flexionado','rojo','corazón','corazones','tono','piel',
    'cara','ojos','jaja','jajaja','jajaj','jeje','mano','pulgar','guiñando','radiante',
    'asombrada','fruncido','ceño','calavera','signo','interrogación','cerrados',
    'llorosos','aprobación','arriba','abajo',
}

# Español · vocabulario coloquial frecuente que el filtro Zipf no atrapa por ir sin
# tilde o por ser jerga (dias, ahi, osea...).
GENERICOS_ES = {
    'mente','sentir','tambien','normal','debes','dias','pienso','chica','chicas','osea',
    'llevo','supongo','cuerpo','meta','bajar','ejercicio','ejercicios','trato','pase',
    'rato','deje','sientes','hice','loco','enserio','talvez','aveces','bro','pareja',
}

# Inglés · el tokenizador \w+ parte "didn't" en "didn"+"t"; al no existir en la lista
# de referencia, esos fragmentos reciben IDF máximo y encabezan el ranking del DB.
CONTRACCIONES_EN = {
    'didn','doesn','wasn','wouldn','isn','couldn','aren','shouldn','hadn','weren','hasn',
    'haven','won','don','can','shan','mustn','needn','ain','didnt','doesnt','wasnt',
    'isnt','couldnt','wouldnt','dont','cant',
}

# Inglés · marcado de la plataforma y nombres de servicios, no lenguaje del dominio.
PLATAFORMA_EN = {
    'http','https','www','com','edit','comment','comments','sub','subreddit','reddit',
    'thread','post','posted','op','imgur','gt','amp','deleted','removed','upvote',
    'downvote','karma','mod','mods','100','anyways','honestly','haha','lol',
    'youtube','facebook','tumblr','twitter','instagram','google','netflix','spotify',
    'skyrim','minecraft','steam','xbox','playstation','android','iphone','windows',
    '2013','2014','2015','2016','2017',
}
RUIDO_EN = CONTRACCIONES_EN | PLATAFORMA_EN


# =============================================================================
# 5b. VARIANTES DE NORMALIZACIÓN DE LA MASA
# =============================================================================

def masa_variante(texto, lexicon, modo='original'):
    """
    Variantes del componente de masa, para el experimento de normalización.

      original : (1+h)/(1+n)          fórmula del paper (ecuación 9)
      tipos    : términos DISTINTOS del lexicón / tipos distintos del texto
      sqrt     : (1+h)/(1+sqrt(n))    penaliza la longitud más suavemente
      log      : (1+h)/(1+log(1+n))   penaliza aún menos
      sin_norm : 1+h                  no penaliza la longitud

    Conclusión del estudio: ninguna supera de forma consistente a 'original'.
    """
    S = set(lexicon)
    w = re.findall(r'\w+', str(texto).lower())
    n = len(w)
    if n == 0:
        return 0.0
    h = sum(1 for x in w if x in S)
    if modo == 'original': return (1 + h) / (1 + n)
    if modo == 'tipos':    return (1 + len(set(w) & S)) / (1 + len(set(w)))
    if modo == 'sqrt':     return (1 + h) / (1 + np.sqrt(n))
    if modo == 'log':      return (1 + h) / (1 + np.log(1 + n))
    if modo == 'sin_norm': return 1.0 + h
    raise ValueError(f'modo desconocido: {modo}')


def masas_variante(textos, lexicon, modo='original'):
    return np.array([masa_variante(t, lexicon, modo) for t in textos])


def cobertura(textos, lexicon):
    """
    Diagnóstico del lexicón: (documentos sin ninguna coincidencia, mediana de
    coincidencias). Si una fracción alta queda en cero, la masa se vuelve
    constante y deja de discriminar.
    """
    if not lexicon:
        return len(textos), 0.0
    S = set(lexicon)
    h = np.array([sum(1 for w in re.findall(r'\w+', str(t).lower()) if w in S)
                  for t in textos])
    return int((h == 0).sum()), float(np.median(h))


# =============================================================================
# 5c. EVALUACIÓN CON PARTICIÓN OFICIAL  (protocolo usado en inglés)
# =============================================================================

def evaluar_split_oficial(d, X_all, lexicon, modo_masa='original',
                          excluir_vacios=True, betas=None, verbose=True):
    """
    Evalúa gSC con la partición oficial del corpus, como el trabajo original.
    El banco de referencia son SOLO los positivos del train oficial.

    d      : dict devuelto por build_erisk_dataset
    X_all  : embeddings de train+test concatenados, en ese orden
    """
    if betas is None:
        betas = np.arange(0.05, 3.0, 0.05)
    n_tr = len(d['train_ids'])
    X_tr, X_te = np.asarray(X_all)[:n_tr], np.asarray(X_all)[n_tr:]
    y_tr, y_te = d['train_y'], d['test_y']
    t_tr, t_te = d['train_texts'], d['test_texts']

    n_vac = 0
    if excluir_vacios:
        keep = [i for i, t in enumerate(t_te) if len(re.findall(r'\w+', t)) > 0]
        n_vac = len(t_te) - len(keep)
        X_te, y_te = X_te[keep], y_te[keep]
        t_te = [t_te[i] for i in keep]

    pos = np.where(y_tr == 1)[0]
    if lexicon:
        m_p = masas_variante([t_tr[i] for i in pos], lexicon, modo_masa)
        m_t = masas_variante(t_te, lexicon, modo_masa)
    else:                                  # ablación: masa uniforme
        m_p, m_t = np.ones(len(pos)), np.ones(len(t_te))

    S_ref = compute_S_ref(X_tr[pos], m_p)
    ratios = compute_ratios(X_te, X_tr[pos], m_t, m_p, S_ref)

    f1s = [f1_score(y_te, classify(ratios, b), zero_division=0) for b in betas]
    i_opt = int(np.argmax(f1s))
    sin_hits, med = cobertura(t_te, lexicon)
    res = {
        'f1_b05': float(f1_score(y_te, classify(ratios, 0.5), zero_division=0)),
        'f1_bopt': float(max(f1s)), 'beta_opt': float(betas[i_opt]),
        'auc': float(roc_auc_score(y_te, ratios)) if len(set(y_te)) > 1 else float('nan'),
        'trivial': float(f1_score(y_te, np.ones_like(y_te), zero_division=0)),
        'S_ref': float(S_ref), 'n_terminos': len(lexicon),
        'n_test': int(len(y_te)), 'n_pos': int(y_te.sum()),
        'docs_sin_hits': sin_hits, 'hits_mediana': med,
        'docs_vacios_excluidos': n_vac, 'evaluacion': 'split oficial',
        'ratios': ratios, 'y': y_te, 'textos': t_te,
    }
    if verbose:
        print(f"  |lex|={len(lexicon):>4}  trivial={res['trivial']:.3f}  "
              f"F1(β=.5)={res['f1_b05']:.3f}  F1(β*)={res['f1_bopt']:.3f} "
              f"(β*={res['beta_opt']:.2f})  AUC={res['auc']:.3f}  "
              f"sin hits: {sin_hits}/{len(t_te)}")
    return res


def ratios_por_lotes(X_test, X_train, m_test, m_train, S_ref, lote=500):
    """
    Igual que compute_ratios pero por lotes y en float32. Necesario a nivel de
    oración en inglés, donde hay ~190 000 frases y la matriz completa no cabe
    en memoria.
    """
    Xtr = np.asarray(X_train, dtype=np.float32)
    Xtr = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-12)
    m_train = np.asarray(m_train, dtype=np.float32)
    out = np.empty(len(X_test), dtype=np.float32)
    for k in range(0, len(X_test), lote):
        Xs = np.asarray(X_test[k:k+lote], dtype=np.float32)
        Xs = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-12)
        cos = np.clip(Xs @ Xtr.T, -1, 1)
        dist = np.maximum(1 - cos, MIN_DIST)
        S = np.minimum(np.outer(m_test[k:k+lote], m_train) / dist**2, MAX_STRENGTH)
        out[k:k+lote] = S.mean(axis=1) / S_ref
    return out


def agregar_por_documento(ratios_unidades, owner, indices_doc, y, modo='mean'):
    """
    Nivel de oración: agrega los puntajes de las frases de cada documento.
    modo: 'max' | 'mean' | 'top5'
    """
    fn = {'max': lambda v: v.max(), 'mean': lambda v: v.mean(),
          'top5': lambda v: np.sort(v)[-5:].mean()}[modo]
    rd, yd = [], []
    for di in indices_doc:
        sel = ratios_unidades[owner == di]
        if len(sel) == 0:
            continue
        rd.append(fn(sel)); yd.append(y[di])
    return np.array(rd), np.array(yd)


def linea_base_trivial(y):
    """F1 del clasificador que marca todo como positivo. Referencia obligatoria."""
    y = np.asarray(y)
    return float(f1_score(y, np.ones_like(y), zero_division=0))


# =============================================================================
# 6. REGISTRO DE RESULTADOS
# =============================================================================


def save_result(path, key, payload):
    """Acumula resultados en un JSON (para la notebook de consolidación)."""
    data = {}
    if os.path.exists(path):
        try:
            data = json.load(open(path))
        except Exception:
            data = {}
    data[key] = payload
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, default=float)
    print(f"  [resultado guardado] {key} -> {path}")

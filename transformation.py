import html
import os 
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
import nltk
from nltk.corpus import brown
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer

try:
    import emoji
except ImportError:
    emoji = None
"""
Config
"""
dataset = "youtube_comments.csv"
output_dir = "preprocessed"
output_file = "transformed_comments.csv"

min_words = 1   # minimum real words (emojis do not count) to keep a comment
duplicate_threshold = 0.95  # cosine similarity above which comments are duplicates (None = exact only)
amharic_stem = "light"  # "light" = rule-based affix stripping, "none" = no Amharic 
stemmer_en = SnowballStemmer("english")

"""
Regular expressions
"""
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
HTML_TAG_RE = re.compile(r"<[^>]+>")
TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
REPEAT_RE = re.compile(r"(.)\1{2,}")                 # 3+ same characters -> 2
ETH_PUNCT_NUM_RE = re.compile("[\u1360-\u137C]")     # Ethiopic punctuation + numerals
DIGIT_RE = re.compile(r"\d+")
DISALLOWED_RE = re.compile(r"[^a-z_'\u1200-\u135A\s]")
EDGE_APOS_RE = re.compile(r"(?<![a-z])'|'(?![a-z])")
EMO_TOKEN_RE = re.compile(r"emo_\S+")
SPACE_RE = re.compile(r"\s+")
EMOJI_FALLBACK_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")
TOKEN_RE = re.compile(r"[\u1200-\u135A]+|emo_[a-z_]+|[a-z]+(?:'[a-z]+)*")
GEEZ_RE = re.compile(r"[\u1200-\u135A]")

def _build_amharic_map():
    pairs = {0x1210: 0x1200,   # ሐ -> ሀ
             0x1280: 0x1200,   # ኀ -> ሀ
             0x1220: 0x1230,   # ሠ -> ሰ
             0x12D0: 0x12A0,   # ዐ -> አ
             0x1340: 0x1338}   # ፀ -> ጸ
    return {src + i: dst + i for src, dst in pairs.items() for i in range(7)}
AMHARIC_MAP = str.maketrans({chr(k): chr(v) for k, v in _build_amharic_map().items()})

def normalize_amharic(s: str) -> str:
    return s.translate(AMHARIC_MAP)

"""
Cleaning functions
"""
def _emoji_to_tokens(s: str) -> str:
    if emoji is None:
        return EMOJI_FALLBACK_RE.sub("emo_emoji", )
    else:
        s = emoji.demojize(s, delimiters=(" emo_", " "))
        return EMO_TOKEN_RE.sub(lambda m: re.sub(r"[^a-z_]", "_", m.group().lower()), s)

def clean_text(s: str) -> str:
    s = html.unescape(str(s))
    s = unicodedata.normalize("NFC", s)
    s = HTML_TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = HASHTAG_RE.sub(r" \1 ", s)
    s = TIMESTAMP_RE.sub(" ", s)
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")
    s = REPEAT_RE.sub(r"\1\1", s)         
    s = _emoji_to_tokens(s)
    s = s.lower()
    s = normalize_amharic(s)
    s = ETH_PUNCT_NUM_RE.sub(" ", s)
    s = DIGIT_RE.sub(" ", s)
    s = DISALLOWED_RE.sub(" ", s)           
    s = EDGE_APOS_RE.sub(" ", s)
    return SPACE_RE.sub(" ", s).strip()

def real_words(tokens):
    return [t for t in tokens if not t.startswith("emo_")]

"""
Language labels
"""
def canon_lang(label) -> str:
    s = str(label).lower()
    if "roman" in s:
        return "romanized_amharic"
    if "mixed" in s:
        return "mixed"
    if "amh" in s:
        return "amharic"
    if s.startswith("en"):
        return "english"
    if "orm" in s or "oromo" in s:
        return "oromo"
    if "tig" in s or s == "tir":
        return "tigrinya"
    return "unknown"

DISPLAY = {
    "amharic": "Amharic",
    "romanized_amharic": "Amharic (romanized) / other Ethiopian",
    "english": "English",
    "oromo": "Afaan Oromoo",
    "tigrinya": "Tigrinya",
    "mixed": "Mixed",
}

# Local-language word lists used to resolve 'unknown' Latin-script comments.
# Words that are also valid English are deliberately avoided in these lists.
AM_LEX = set("""yene ene ante anchi betam tiru tiri naw nachew aydelem ayidelem ayedelem aychalim
    yelem yelew alew alu alehu aleh nebr nebere nebet nebs enji enj gn ende endet endih endezi
    yemi yemiseraw yemiyasaz hager agerachen agere ager hizb hzb sewoch lij lijoch abat enat enate
    wetader wede west wist beteseb gize gizew zare bezu bzu mejemeriya meche mecham mn minew mnew
    yehone honal yihon tebarek amesegnalehu egziabher egziabehr egzihabher amlak selam fikir
    konjo yetemare ere wey wye woy yichin dnk neger beluat ayeseram yeseram yemeseraw lemehone
    ethiopiyawit gazwtegna enate abichu abiye mejemeria tebebeye demket gobez wenet newe nawe
    endalewe seletenekole yemengestena nebrete jegnochachen yemsegen yalale kechen worada""".split())

OM_LEX = set("""fi kan akka dha miti hin irra keessa waan isaa isaan kana sana immoo garuu ykn ammo
    ture jira jiru jirra jedhu jedhan galatoomaa galatoomi galatoma nagaa oromiyaa oromoo biyya
    biyyaa namni nama ta'e tahe gaarii baay'ee baayyee yeroo hojii mootummaa uummata ummata
    ummanii keenya koo kee nuti isin qabaa qaba kabajamuu abba barattee badhaate raawwanna
    itoophiyaa itoophiyaan fiqiri maaloo dubbii bara guyyaa gara egaa uumaa waaqayyo""".split())

AM_PREFIX_RE = re.compile(r"^(ye|yem|yet|bem|bet|lem|aye|ayi)[a-z]{3,}")
AM_SUFFIX_RE = re.compile(r"[a-z]{3,}(och|ochu|ochen|ochun|achew|achen|achin|alew|wal|ewn)$")
OM_PATTERN_RE = re.compile(r"(aa|ii|uu|dh|ph)")

# Social / news words that are missing from general English corpora
EN_EXTRA = set("""wow amen ok okay congrats congratulation congratulations thanks lol omg bravo yep nope
    hey please god bless awesome genocide corrupt corruption leader leaders government
    ethiopia ethiopian eritrea eritrean tigray oromo amhara abiy ahmed addis ababa africa african
    mashaallah inshallah""".split())

def build_english_vocab(stop_full):
    try:
        words = brown.words()
    except LookupError:
        nltk.download("brown", quiet=True)
        words = brown.words()
    counts = Counter(w.lower() for w in words if w.isalpha())
    vocab = {w for w, n in counts.items() if n >= 2 and len(w) > 2}
    vocab |= stop_full | EN_EXTRA
    return vocab - AM_LEX - OM_LEX        # local lexicons win on ambiguous words

def resolve_latin_language(words, vocab_en):
    n = len(words)
    en = om = am = 0
    for t in words:
        if t in OM_LEX:
            om += 1
        elif t in AM_LEX:
            am += 1
        elif t in vocab_en:
            en += 1
        elif OM_PATTERN_RE.search(t):
            om += 1
        elif AM_PREFIX_RE.match(t) or AM_SUFFIX_RE.match(t):
            am += 1
    en_r, om_r, am_r = en / n, om / n, am / n
    if en_r >= 0.7:
        return "english", "lexicon"
    if om_r >= 0.4 and om >= am:
        return "oromo", "lexicon"
    if en_r >= 0.3:
        return "mixed", "lexicon"

    return "romanized_amharic", "lexicon" if (am_r + om_r) >= 0.3 else "fallback"

def resolve_unknown(text_clean, vocab_en):
    tokens = TOKEN_RE.findall(text_clean)
    words = real_words(tokens)
    geez = [w for w in words if GEEZ_RE.match(w)]
    if geez:
        ratio = len(geez) / len(words)
        return ("amharic" if ratio >= 0.6 else "mixed"), "script"
    return resolve_latin_language(words, vocab_en)

"""
stop words
"""
def build_stopwords():
    import nltk
    try:
        from nltk.corpus import stopwords
        en_full = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        en_full = set(stopwords.words("english"))
    # negations carry sentiment -> keep them
    keep = {"no", "nor", "not", "never"} | {w for w in en_full if "n't" in w} | {
        "don", "didn", "doesn", "hadn", "hasn", "haven", "isn", "mightn", "mustn",
        "needn", "shan", "shouldn", "wasn", "weren", "won", "wouldn", "couldn", "aren"}
    en = en_full - keep

    # STARTER list of Amharic function words (no sentiment). Extend it for your data.
    am_raw = """ነው ናቸው ነበር ነበሩ ነኝ ነህ ነሽ ነን ናችሁ ላይ ውስጥ እና ወደ ግን እንደ ይህ ይሄ ያ ይህን
                ይህንን ያን እኔ እኛ እሱ እሷ እነሱ እናንተ አንተ አንቺ እርስዎ ወይም ደግሞ ብቻ ሁሉ ሁሉም ጋር
                ስለ ከዚህ ከዚያ በዚህ በዚያ እንዲሁ እንዲሁም እንጂ አለ አሉ ሆነ ሆኖ ሆኖም ነገር ምክንያቱም
                እስከ ድረስ ወዘተ"""
    am = {normalize_amharic(w) for w in am_raw.split()}
    om = set("fi kan akka dha hin irra keessa waan isaa isaan kana sana ni immoo garuu ykn ammo "
             "ture jira jiru".split())
    rom_am = set("new naw newe nawe ende gin gn enji enj ena wede west wist ye be le ke".split())
    ti = {normalize_amharic(w) for w in "ኣብ ናይ እዩ ኢዩ እቲ እዚ ኣነ ኢና".split()}

    stop = {
        "english": en,
        "amharic": am,
        "romanized_amharic": rom_am | en,
        "oromo": om | en,
        "tigrinya": ti,
        "mixed": en | am | rom_am,
    }
    return stop, en_full

def top_document_frequency_words(texts, n=100):
    df_counter = Counter()
    for t in texts:
        df_counter.update(set(TOKEN_RE.findall(t)))
    return df_counter.most_common(n)

"""
Stemming
"""
AM_SUFFIXES = sorted(["ዎችን", "ኦችን", "ዎቹን", "ዎቹ", "ዎች", "ኦች", "ን"], key=len, reverse=True)
AM_PREFIXES = ["የ", "በ", "ለ", "ከ"]


def amharic_light_stem(w: str) -> str:
    for suf in AM_SUFFIXES:
        min_rest = 3 if suf == "ን" else 2
        if w.endswith(suf) and len(w) - len(suf) >= min_rest:
            w = w[: -len(suf)]
            break
    for pre in AM_PREFIXES:
        if w.startswith(pre) and len(w) - 1 >= 3:
            w = w[1:]
            break
    return w


def stem_tokens(tokens, group):
    out = []
    for t in tokens:
        if GEEZ_RE.match(t):
            if amharic_stem == "light" and group in ("amharic", "mixed"):
                t = amharic_light_stem(t)
        elif not t.startswith("emo_") and group in ("english", "mixed"):
            t = stemmer_en.stem(t)
        out.append(t)
    return out

"""
Near duplicate detection
"""
def drop_near_duplicates(df, text_col, threshold):
    n = len(df)
    if n < 2:
        return df
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True).fit_transform(df[text_col])
    nn = NearestNeighbors(radius=1 - threshold, metric="cosine", algorithm="brute").fit(X)
    neighbours = nn.radius_neighbors(X, return_distance=False)
    keep = np.ones(n, dtype=bool)
    base = df["dup_count"].to_numpy()
    dup = base.copy()
    for i in range(n):
        if not keep[i]:
            continue
        for j in neighbours[i]:
            if j > i and keep[j]:
                keep[j] = False
                dup[i] += base[j]
    out = df.assign(dup_count=dup)
    return out[keep]
"""
The full pipeline 
"""
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    def log(step, d):
        print(f"{step:<48}{len(d):>7} rows")

    log("loaded", df)
    if "language_method" in df.columns:
        df = df[df["language_method"].astype(str) != "no_letters"]
        log("removed language_method == no_letters", df)
    if "language" not in df.columns:
        df["language"] = "unknown"
    df = df[df["comment_text"].notna()].copy()

    # 1. Clean + normalise
    df["text_clean"] = df["comment_text"].map(clean_text)
    tokens = [TOKEN_RE.findall(t) for t in df["text_clean"]]
    df["n_words"] = [len(real_words(t)) for t in tokens]
    df = df[df["n_words"] >= max(min_words, 1)]          # also removes emoji-only comments
    tokens = [TOKEN_RE.findall(t) for t in df["text_clean"]]
    log("cleaned; removed emoji-only / too-short comments", df)

    # 2. Language: keep original labels, resolve 'unknown' automatically
    stop, en_full = build_stopwords()
    vocab_en = build_english_vocab(en_full)
    group = df["language"].map(canon_lang).tolist()
    source = ["original"] * len(df)
    for i, (g, text) in enumerate(zip(group, df["text_clean"])):
        if g == "unknown":
            group[i], source[i] = resolve_unknown(text, vocab_en)
    df["language"] = [DISPLAY[g] for g in group]
    df["language_source"] = source
    df["_group"] = group

    # 3. Stop-words and stemming (language aware)
    no_stop = [[w for w in toks if w not in stop[g]] for toks, g in zip(tokens, group)]
    stemmed = [stem_tokens(toks, g) for toks, g in zip(no_stop, group)]
    df["text_tokens"] = [" ".join(t) for t in no_stop]        # for char n-gram TF-IDF / embeddings
    df["text_stemmed"] = [" ".join(t) for t in stemmed]       # for word TF-IDF
    df = df[[len(real_words(t.split())) > 0 for t in df["text_tokens"]]]
    log("removed comments empty after stop-words", df)

    # 4. Duplicates: exact, then near-duplicates (copy-paste spam with small edits)
    df["dup_count"] = df.groupby("text_clean")["text_clean"].transform("size")
    df = df.drop_duplicates("text_clean", keep="first")
    log("removed exact duplicates", df)
    if duplicate_threshold:
        df = drop_near_duplicates(df.reset_index(drop=True), "text_tokens", duplicate_threshold)
        log("removed near-duplicates", df)

    cols = ["comment_id", "video_id", "publish_date", "platform", "comment_text", "language",
            "language_source", "text_clean", "text_tokens", "text_stemmed", "dup_count"]
    return df[[c for c in cols if c in df.columns]].reset_index(drop=True)


def build_features(df, svd_components=150):
    def reduce(X):
        k = max(2, min(svd_components, X.shape[1] - 1, X.shape[0] - 1))
        Z = TruncatedSVD(n_components=k, random_state=42).fit_transform(X)
        return Normalizer(copy=False).fit_transform(Z)

    Xw = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                         ngram_range=(1, 2), min_df=3, max_df=0.9,
                         sublinear_tf=True).fit_transform(df["text_stemmed"])
    Xc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_df=0.9,
                         max_features=60000, sublinear_tf=True).fit_transform(df["text_tokens"])
    return reduce(Xw), reduce(Xc)


def main():
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(dataset, encoding="utf-8-sig")
    out = preprocess(df)
    path = os.path.join(output_dir, output_file)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print("\nLanguage distribution:\n", out["language"].value_counts().to_string())
    print("\nHow language was decided:\n", out["language_source"].value_counts().to_string())
    print(f"\nSaved {len(out)} rows to {path}")

if __name__ == "__main__":
    main()
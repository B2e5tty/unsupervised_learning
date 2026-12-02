import os
import re
import warnings
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (accuracy_score, adjusted_rand_score, classification_report,
                             f1_score, normalized_mutual_info_score)

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="Glyph")

"""
Config
"""
clustered_CSV = "results/clustering/clustered_comments.csv"
metric_CSV = "results/clustering/clustering_metrics.csv"
out_dir = "results/sentiment"
annotation_file = os.path.join(out_dir, "annotation_sample.csv")

K = 3
N_annotate = 300                 
MIN_PER_CLUSTER = 15             
MIN_ANNOTATED = 30              
POS_THRESHOLD = 0.15             # lexicon score > +0.15 -> positive, < -0.15 -> negative
primary_algorithm = "kmeans"         
MIN_GROUP_SIZE = 20              # smallest video / month group shown in distribution tables
TOP_VIDEOS = 10


manual_cluster_map = {}

ALGOS = {"kmeans": "K-Means", "kmedoids": "K-Medoids", "agglomerative": "Agglomerative (Ward)"}
CLUSTER_COLS = {a: f"{a}_cluster" for a in ALGOS}
SENTIMENTS = ["negative", "neutral", "positive"]
COLORS = {"negative": "#c44e52", "neutral": "#8c8c8c", "positive": "#55a868"}

"""
Sentiment lexicons
"""
TOKEN_RE = re.compile(r"[\u1200-\u135A]+|emo_[a-z_]+|[a-z]+(?:'[a-z]+)*")
GEEZ_RE = re.compile(r"[\u1200-\u135A]")

def _amharic_map():
    pairs = {0x1210: 0x1200, 0x1280: 0x1200, 0x1220: 0x1230, 0x12D0: 0x12A0, 0x1340: 0x1338}
    return str.maketrans({chr(s + i): chr(d + i) for s, d in pairs.items() for i in range(7)})

_AM_MAP = _amharic_map()

AM_POS = "ጥሩ ምርጥ ድንቅ ደስ ደስታ ፍቅር ሰላም ድል ጀግና ጀግኖች ኩራት አኮራን ልማት እድገት ስኬት አመሰግናለሁ እናመሰግናለን ምስጋና አሜን ይባርክ ተስፋ ውብ ቆንጆ ታላቅ ክብር በርታ ጠንካራ አስደናቂ አስደሳች አድናቆት ብርቱ"
AM_NEG = "መጥፎ ክፉ ሌባ ሌቦች ሙስና ውሸት ውሸታም ጦርነት ረሃብ ችግር ግፍ ስቃይ ጥላቻ ዘረኝነት ዘረኛ አምባገነን ግድያ ሞት ውድቀት እፍረት ሀፍረት ወንጀለኛ ሽብር ማጭበርበር ሰቆቃ ጭቆና"
ROM_POS = "tiru tiri konjo melkam amesegnalehu amesegnalew enamesegnalen yibarek yebarek tebarek tebareku tabarku jegna jegnaw jegnoch jegina gobez fikir fiker selam des desta ayzoh ayzosh ayzon berta bertu"
ROM_NEG = "lebawoch leba wushet wusheta wushetam gif sikay chigir chgr dekam tilat hasat"
OM_POS = "galatoomaa galatoomi galatoma gaarii bareedaa bareedadha bareeda jabaadhu jabaadhuu jabaa tumsaa injifannoo jaalala jaalalaa nagaa badhaate badhaasa baga gammachuu gammadu kabajamuu gootaa goota misooma guddina guddinni milkaa'ina eebba eebbisu amanamaa"
OM_NEG = "hamaa hammeenya kijiba sobaa soba hanna saamicha cunqursaa cunqurfamne rakkoo rakkina ajjeechaa duuti dhiphina jibba jibbaa diinaa gowwaa hiyyummaa beelaa waraana"
EN_POS = "good great best love amazing thanks thank congratulations proud blessed beautiful wonderful excellent hero brilliant"
EN_NEG = "bad worst hate stupid fake liar corrupt shame disgusting terrible useless idiot"   # only used if VADER is unavailable
NEGATORS = {"not", "no", "never", "aydelem", "ayidelem", "ayedelem", "hin", "miti",
            "አይደለም", "አይ"}

LEX = {}                                       
LEX_GEEZ = []                                    
for words, pol in [(AM_POS, 1), (AM_NEG, -1), (ROM_POS, 1), (ROM_NEG, -1), (OM_POS, 1), (OM_NEG, -1)]:
    for w in words.split():
        w = w.translate(_AM_MAP)
        LEX[w] = pol
        if GEEZ_RE.match(w) and len(w) >= 3:
            LEX_GEEZ.append((w, pol))

EMO_NEG = ("crying", "sob", "angry", "pouting", "thumbs_down", "broken_heart", "vomit", "poo",
           "clown", "rolling_eyes", "symbols_on_mouth", "disappointed", "worried", "anguished",
           "frowning", "nauseated", "skull", "middle_finger", "enraged", "confounded", "weary",
           "unamused")
EMO_POS = ("heart", "clapping", "thumbs_up", "party", "popper", "biceps", "kiss", "smiling_face",
           "grinning", "star_struck", "hundred", "folded_hands", "raising_hands", "rose",
           "sparkles", "fire", "trophy", "medal", "ok_hand", "victory", "partying", "blush",
           "sunglasses", "hugging", "salute")

def emoji_polarity(token):
    if any(k in token for k in EMO_NEG):
        return -1
    if any(k in token for k in EMO_POS):
        return 1
    return 0

def word_polarity(token):
    if token in LEX:
        return LEX[token]
    if GEEZ_RE.match(token):
        for w, pol in LEX_GEEZ:
            if w in token:
                return pol
    return 0

def load_vader():
    try:
        try:
            return SentimentIntensityAnalyzer()
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
            return SentimentIntensityAnalyzer()
    except Exception as e:
        print(f"VADER not available ({type(e).__name__}); using a tiny English fallback list.")
        for w in EN_POS.split():
            LEX[w] = 1
        for w in EN_NEG.split():
            LEX[w] = -1
        return None

def score_comment(text, vader):
    tokens = TOKEN_RE.findall(str(text))
    pos = neg = e_pos = e_neg = 0
    for i, t in enumerate(tokens):
        if t.startswith("emo_"):
            p = emoji_polarity(t)
            e_pos += p > 0
            e_neg += p < 0
        else:
            p = word_polarity(t)
            if p and i > 0 and tokens[i - 1] in NEGATORS:
                p = -p
            pos += p > 0
            neg += p < 0
    s_words = (pos - neg) / (pos + neg) if pos + neg else 0.0
    s_emoji = (e_pos - e_neg) / (e_pos + e_neg) if e_pos + e_neg else 0.0
    latin = " ".join(t for t in tokens if t.isascii() and not t.startswith("emo_"))
    s_vader = vader.polarity_scores(latin)["compound"] if (vader and latin) else 0.0

    signals = [(s_words, 1.0, pos + neg > 0), (s_emoji, 0.7, e_pos + e_neg > 0),
               (s_vader, 1.0, abs(s_vader) > 1e-9)]
    present = [(s, w) for s, w, ok in signals if ok]
    if not present:
        return 0.0, False
    return sum(s * w for s, w in present) / sum(w for _, w in present), True


def to_label(score):
    return "positive" if score > POS_THRESHOLD else "negative" if score < -POS_THRESHOLD else "neutral"

"""
Annotation
"""
LABEL_ALIASES = {"p": "positive", "pos": "positive", "positive": "positive",
                 "neg": "negative", "negative": "negative",
                 "neu": "neutral", "neutral": "neutral"}

def make_annotation_sample(df):
    rng = np.random.RandomState(42)
    chosen = set(rng.choice(df.index, min(N_annotate, len(df)), replace=False))
    for col in CLUSTER_COLS.values():
        for _, g in df.groupby(col):
            have = len(chosen & set(g.index))
            if have < MIN_PER_CLUSTER:
                pool = np.array(sorted(set(g.index) - chosen))
                take = min(MIN_PER_CLUSTER - have, len(pool))
                if take:
                    chosen |= set(rng.choice(pool, take, replace=False))
    sample = df.loc[sorted(chosen), ["comment_id", "comment_text", "language"]].sample(frac=1, random_state=42)
    sample["manual_sentiment"] = ""
    sample["notes"] = ""
    return sample

def load_annotations(df):
    if not os.path.exists(annotation_file):
        make_annotation_sample(df).to_csv(annotation_file, index=False, encoding="utf-8-sig")
        print(f"\nCreated {annotation_file} ({N_annotate}+ comments).\n"
              "Fill the 'manual_sentiment' column (positive / negative / neutral) and run this script again.")
        return None
    ann = pd.read_csv(annotation_file, encoding="utf-8-sig", dtype={"comment_id": str})
    ann["manual_sentiment"] = (ann["manual_sentiment"].fillna("").astype(str).str.strip().str.lower()
                               .map(LABEL_ALIASES))
    ann = ann.dropna(subset=["manual_sentiment"])
    if len(ann) < MIN_ANNOTATED or ann["manual_sentiment"].nunique() < 2:
        print(f"\nOnly {len(ann)} valid manual labels in {annotation_file} "
              f"(need >= {MIN_ANNOTATED} and at least 2 classes). Using provisional lexicon mapping.")
        return None
    merged = df.assign(comment_id=df["comment_id"].astype(str)).merge(
        ann[["comment_id", "manual_sentiment"]], on="comment_id", how="inner")
    print(f"\nLoaded {len(merged)} manually annotated comments: "
          f"{merged['manual_sentiment'].value_counts().to_dict()}")
    return merged

"""
Cluster sentiment
"""
def lexicon_mapping(df, col):
    order = df.groupby(col)["lexicon_score"].mean().sort_values().index.tolist()
    return {int(order[0]): "negative", int(order[1]): "neutral", int(order[2]): "positive"}

def annotation_mapping(annotated, col):
    M = (pd.crosstab(annotated[col], annotated["manual_sentiment"])
         .reindex(index=range(K), columns=SENTIMENTS, fill_value=0).to_numpy())
    rows, cols = linear_sum_assignment(-M)
    return {int(r): SENTIMENTS[c] for r, c in zip(rows, cols)}

"""
Evaluation
"""
def evaluate(annotated, df_all):
    y = annotated["manual_sentiment"]
    rows, reports = [], []
    for algo, col in CLUSTER_COLS.items():
        pred = annotated[f"{algo}_sentiment"]
        rows.append({
            "algorithm": ALGOS[algo],
            "ARI_vs_manual": round(adjusted_rand_score(y, annotated[col]), 4),
            "NMI_vs_manual": round(normalized_mutual_info_score(y, annotated[col]), 4),
            "accuracy": round(accuracy_score(y, pred), 4),
            "macro_F1": round(f1_score(y, pred, labels=SENTIMENTS, average="macro", zero_division=0), 4),
        })
        reports.append(f"=== {ALGOS[algo]} (mapping: {df_all.attrs['mapping_source'][algo]}) ===\n"
                       + classification_report(y, pred, labels=SENTIMENTS, zero_division=0)
                       + "\nconfusion matrix (rows = manual, cols = predicted):\n"
                       + pd.crosstab(y, pred).reindex(index=SENTIMENTS, columns=SENTIMENTS,
                                                      fill_value=0).to_string() + "\n")
    lex = annotated["lexicon_sentiment"]
    rows.append({"algorithm": "Lexicon indicators only (baseline)", "ARI_vs_manual": np.nan,
                 "NMI_vs_manual": np.nan, "accuracy": round(accuracy_score(y, lex), 4),
                 "macro_F1": round(f1_score(y, lex, labels=SENTIMENTS, average="macro", zero_division=0), 4)})
    rows.append({"algorithm": "Majority class (baseline)", "ARI_vs_manual": 0.0, "NMI_vs_manual": 0.0,
                 "accuracy": round(y.value_counts(normalize=True).max(), 4), "macro_F1": np.nan})
    ev = pd.DataFrame(rows)
    if os.path.exists(metric_CSV):                       
        internal = pd.read_csv(metric_CSV)
        ev = ev.merge(internal.drop(columns=["cluster_sizes"], errors="ignore"),
                      on="algorithm", how="left")
    return ev, "\n".join(reports)


"""
Distribution
"""
def distribution(df, label_col, group_col):
    sub = df.dropna(subset=[group_col])
    counts = sub[group_col].value_counts()
    keep = counts[counts >= MIN_GROUP_SIZE].index
    sub = sub[sub[group_col].isin(keep)]
    pct = (pd.crosstab(sub[group_col], sub[label_col], normalize="index") * 100).round(1)
    pct = pct.reindex(columns=SENTIMENTS, fill_value=0)
    pct.insert(0, "n_comments", sub[group_col].value_counts().reindex(pct.index))
    return pct

def plot_distribution(pct, title, path):
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(pct) + 3), 4.5))
    pct[SENTIMENTS].plot(kind="bar", stacked=True, ax=ax, color=[COLORS[s] for s in SENTIMENTS])
    ax.set_ylabel("% of comments")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


"""
Main
"""
def main():
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(clustered_CSV, encoding="utf-8-sig") 
    if "comment_id" not in df.columns:
        df.insert(0, "comment_id", np.arange(len(df)))
    print(f"{len(df)} clustered comments")

    # 1. sentiment indicators for every comment
    vader = load_vader()
    scored = [score_comment(t, vader) for t in df["text_clean"].fillna("")]
    df["lexicon_score"] = [round(s, 4) for s, _ in scored]
    df["has_indicator"] = [h for _, h in scored]
    df["lexicon_sentiment"] = df["lexicon_score"].map(to_label)
    print(f"comments with at least one sentiment indicator: {df['has_indicator'].mean():.1%}")

    # 2. manual annotation (creates the template on the first run)
    annotated = load_annotations(df)

    # 3. cluster -> sentiment mapping (override > manual annotation > provisional lexicon)
    mapping_source, mappings = {}, {}
    for algo, col in CLUSTER_COLS.items():
        if algo in manual_cluster_map: 
            mappings[algo], mapping_source[algo] = manual_cluster_map[algo], "manual override"
        elif annotated is not None:
            mappings[algo], mapping_source[algo] = annotation_mapping(annotated, col), "manual annotation"
        else:
            mappings[algo], mapping_source[algo] = lexicon_mapping(df, col), "lexicon ranking (PROVISIONAL)"
        df[f"{algo}_sentiment"] = df[col].map(mappings[algo])
    df.attrs["mapping_source"] = mapping_source

    # 4. cluster sentiment profile
    profile = []
    for algo, col in CLUSTER_COLS.items():
        for c in range(K):
            g = df[df[col] == c]
            share = g["lexicon_sentiment"].value_counts(normalize=True)
            profile.append({
                "algorithm": ALGOS[algo], "cluster": c, "size": len(g),
                "mean_lexicon_score": round(g["lexicon_score"].mean(), 3),
                "pct_positive_indicators": round(100 * share.get("positive", 0), 1),
                "pct_neutral_indicators": round(100 * share.get("neutral", 0), 1),
                "pct_negative_indicators": round(100 * share.get("negative", 0), 1),
                "pct_with_any_indicator": round(100 * g["has_indicator"].mean(), 1),
                "assigned_sentiment": mappings[algo][c], "mapping_source": mapping_source[algo]})
    profile = pd.DataFrame(profile)
    profile.to_csv(os.path.join(out_dir, "cluster_sentiment_profile.csv"), index=False)
    print("\n" + profile.to_string(index=False))

    # 5. evaluation against manual labels
    if annotated is not None:
        ann_eval = annotated.copy()
        ann_eval["lexicon_sentiment"] = ann_eval["lexicon_sentiment"]
        for algo, col in CLUSTER_COLS.items():
            ann_eval[f"{algo}_sentiment"] = ann_eval[col].map(mappings[algo])
        ev, report = evaluate(ann_eval, df)
        ev.to_csv(os.path.join(out_dir, "sentiment_evaluation.csv"), index=False)
        with open(os.path.join(out_dir, "classification_reports.txt"), "w", encoding="utf-8") as f:
            f.write(report)
        print("\nEvaluation against manual annotation:\n" + ev.to_string(index=False))
        print("\nNote: accuracy/F1 use the same labelled sample that fixed the cluster->sentiment "
              "mapping, so they are optimistic; ARI and NMI do not depend on the mapping.")
        best = ev[ev["algorithm"].isin(ALGOS.values())].sort_values("NMI_vs_manual", ascending=False).iloc[0]
        if best["NMI_vs_manual"] < 0.1:
            print("ARI/NMI are close to 0: the clusters mostly reflect topic or language, not sentiment. "
                  "Discuss this in the report.")

    # 6. sentiment distribution across sources, publication periods and languages
    dates = pd.to_datetime(df.get("publish_date"), errors="coerce", utc=True)
    df["month"] = dates.dt.tz_convert(None).dt.to_period("M").astype(str).where(dates.notna())
    top_videos = df["video_id"].value_counts().head(TOP_VIDEOS).index if "video_id" in df else []
    df["source_video"] = df["video_id"].where(df["video_id"].isin(top_videos)) if "video_id" in df else np.nan
    groups = {"source_video": "by_video", "month": "by_month", "language": "by_language"}
    for label_col in [f"{primary_algorithm}_sentiment", "lexicon_sentiment"]: 
        for group_col, tag in groups.items():
            if group_col not in df or df[group_col].isna().all():
                continue
            pct = distribution(df, label_col, group_col)
            if pct.empty:
                continue
            name = f"sentiment_{tag}_{label_col.replace('_sentiment', '')}"
            pct.to_csv(os.path.join(out_dir, name + ".csv"), encoding="utf-8-sig")
            plot_distribution(pct, f"Sentiment {tag.replace('_', ' ')} ({label_col.replace('_sentiment', '')})",
                              os.path.join(out_dir, name + ".png"))

    # 7. final dataset
    keep = ["comment_id", "video_id", "publish_date", "platform", "comment_text", "language",
            "lexicon_score", "lexicon_sentiment", "has_indicator"] + list(CLUSTER_COLS.values()) + \
           [f"{a}_sentiment" for a in ALGOS]
    df[[c for c in keep if c in df.columns]].to_csv(
        os.path.join(out_dir, "sentiment_results.csv"), index=False, encoding="utf-8-sig")
    print(f"\nDone. Results in ./{out_dir}/")
    if annotated is None:
        print("REMINDER: cluster sentiments above are PROVISIONAL until you annotate the sample.")


if __name__ == "__main__":
    main()
import csv
import json
import os
import re
import time
from urllib.error import HTTPError as UrlHTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

api_key = os.environ.get("YOUTUBE_API_KEY")
channels = [
    {"name": "EBC World", "type": "handle", "value": "@EBCworld"},
    {"name": "Fana Broadcasting","type": "custom_url","value": "https://www.youtube.com/c/fanabroadcastingcorporate"},
    {"name": "EBS TV", "type": "handle", "value": "@ebstvworldwide"}
]
Target = 5500
cap_steps = [150, 500, 5000, 5000]
max_videos = 350
include_replies = False
out_file = "youtube_comments.csv"
platform = ["YOUTUBE"]
FIELDS = ["comment_id", "comment_text", "publish_date","video_id", "video_title", "language", "language_method","like_count"]

"""
Language detection based on script and lexicon.
"""
ETHIOPIC = re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF]")
LATIN = re.compile(r"[A-Za-z]")
URL_MENTION = re.compile(r"https?://\S+|@\w+")
TOKEN = re.compile(r"[a-z']+")

TIGRINYA_HINTS = {"ኣብ", "እዩ", "ኢዩ", "ናይ", "ኣይ", "ኢና", "ንሕና", "ኣለዎ", "እቲ", "ኣነ"}

EN = {"the", "and", "is", "are", "of", "to", "in", "that", "for", "with", "this",
      "you", "it", "we", "they", "on", "be", "have", "not", "was", "but", "all",
      "will", "our", "your", "from", "what", "good", "great", "thanks", "thank",
      "god", "bless", "nice", "people", "country", "government", "very", "so"}

OM = {"kan", "akka", "fi", "dha", "miti", "hin", "irra", "keessa", "waan", "isaa",
      "isaan", "jedhu", "jedhan", "galatoomaa", "galatoomi", "nagaa", "oromiyaa",
      "oromoo", "biyya", "namni", "nama", "ta'e", "ture", "gaarii", "baay'ee",
      "baayyee", "yeroo", "hojii", "mootummaa", "uummata", "kana", "sana", "ani",
      "ati", "inni", "isheen", "jira", "jiru", "egaa", "garuu", "immoo", "ykn",
      "maaloo", "dubbii", "bara", "guyyaa", "dhaan", "gara", "ni", "akkasumas",
      "waaqayyo", "uumaa", "jiraa", "nuti", "isin", "koo", "kee"}

AM_LATIN = {"yene", "ante", "antchi", "betam", "bzu", "eshi", "selam", "enamesegnalen",
            "amesegnalehu", "egziabher", "ewnet", "yemiyasaz", "naw", "alem", "yalew",
            "lemin", "minew", "ende", "gin", "bicha", "tebarek", "yihe", "yih", "yemi",
            "endet", "ene", "ethiopia", "hizb", "hager", "ager", "wedaje", "konjo",
            "abiy", "amlak", "tiru", "yaleh", "alew", "yetegebaw", "bemeskel"}

def detect_language(text: str):
    clean = URL_MENTION.sub("", text.lower())
    eth = len(ETHIOPIC.findall(clean))
    lat = len(LATIN.findall(clean))
    letters = eth + lat

    if letters < 2:     # emojis, symbols, or very very short comments
        return "unknown", "no_letters"

    if eth / letters >= 0.6:   # 60% or more of the letters are Ethiopic
        word = set(clean.split())
        if word & TIGRINYA_HINTS:  
            return "tigrinya", "script+lexicon"
        return "amharic", "script"

    if eth > 0 and lat > 0 and eth / letters >= 0.2:   # mixed used of amharic and latin letters, at least 20% of the letters are Ethiopic
        return "mixed(amharic+latin)", "script"

    tokens = TOKEN.findall(clean.lower().replace("’", "'"))   # tokenize the text into words, considering only Latin letters and apostrophes
    if not tokens:
        return "unknown", "no_tokens"

    scores = {
        "eng": sum(t in EN for t in tokens),
        "orm": sum(t in OM for t in tokens),
        "amh(romanized)": sum(t in AM_LATIN for t in tokens)
    }
 
    best = max(scores, key=scores.get)    
    hits = scores[best]
    tied = list(scores.values()).count(hits) > 1

    if not tied and (hits >= 2 or hits/len(tokens) >= 0.3):  # at least 2 hits or 30% of the tokens are in the lexicon
        return best, "lexicon"
    return "unknown", "low_confidence"  # tie score of langauges

"""
API helper functions
"""
def call_api(request, retries = 4):
    for attempt in range(retries):
        try:
            return request.execute()
        except HttpError as e:
            status = e.resp.status
            if status in (500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** attempt)  # exponential backoff
                continue
            raise
        except (ConnectionError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)  # exponential backoff

def get_uploads_playlist(yt,handle):
    if handle["type"] == "custom_url":
        custom_name = handle["value"].strip().rstrip("/").split("/")[-1]
        """
        This code was used to search for the channel ID based on the custom URL, but it is commented out because it may not be necessary if the channel ID is known.
        resp = call_api(yt.search().list(part="snippet",q=custom_name,type="channel",maxResults=50))

        items = resp.get("items", [])
        for i, item in enumerate(items, start=1):
            print(
                f"{i}. {item['snippet']['title']} "
                f"| {item['id']['channelId']}"
            )

        channel_id = input("Enter the correct channel ID: ").strip()
        """

        resp = call_api( yt.channels().list(part="contentDetails",id="UCZtXd8pSeqURf5MT2fqE51g"))
    else:    
        channel_handle = handle["value"].strip().lstrip("@")
        resp = call_api(yt.channels().list(part="contentDetails", forHandle=channel_handle))
    items = resp.get("items", [])
    if not items:
        raise ValueError(f"Channel not found for handle {handle}")
    return items[0]["contentDetails"]["relatedPlaylists"]["uploads"]

def list_videos(yt, playlist_id, max_videos):
    videos, token = [], None
    while len(videos) < max_videos:
        resp = call_api(yt.playlistItems().list(
            part="snippet",
            playlistId=playlist_id,
            maxResults=50,
            pageToken=token
        ))
        for it in resp["items"]:
            sn = it["snippet"]
            videos.append((sn["resourceId"]["videoId"], sn["title"]))

        token = resp.get("nextPageToken")
        if not token:
            break
    return videos[:max_videos]

def fetch_comments(yt, video_id, cap):
    token, count = None, 0
    while count < cap:
        try:
            resp = call_api(yt.commentThreads().list(part="snippet", videoId=video_id, maxResults=100,
                order="time", textFormat="plainText", pageToken=token))

        except HttpError as e:
            reason = str(e)
            if e.resp.status == 403 and ("commentsDisabled" in reason or "disabled" in reason):
                print(f"Comments are disabled for video {video_id}. Skipping.")
            else: print(f" error on {video_id}: {e.resp.status}, skipping") 
            return

        for thread in resp.get("items",[]):
            top = thread["snippet"]["topLevelComment"]
            yield top, False
            count += 1
            if include_replies:
                for rep in thread.get("replies", {}).get("comments", []):
                    yield rep, True
                    count += 1
            if count >= cap:
                return
        token = resp.get("nextPageToken") 
        if not token:
            return

"""
MAIN
"""
def load_seen_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return {row["comment_id"] for row in reader}

def main():
    yt = build("youtube", "v3", developerKey=api_key, cache_discovery=False)
    videos = []

    for handle in channels:
        playlist = get_uploads_playlist(yt,handle)
        vids = list_videos(yt, playlist, max_videos)
        print(f"{handle}: {len(vids)} videos found")
        videos.extend(vids)

    seen = load_seen_ids(out_file)
    total = len(seen)
    print(f"Already collected: {total}")

    new_file = not os.path.exists(out_file)

    with open(out_file, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()

        for cap in cap_steps:
            if total >= Target:
                break
            for video_id, video_title in videos:
                if total >= cap:
                    break
                print(f"\n--- Pass with per-video cap = {cap} ---")

                for video_id, title in videos:
                    if total >= Target:
                        break
                    added = 0
                    for c,is_reply in fetch_comments(yt, video_id, cap):
                        cid = c["id"]
                        if cid in seen:
                            continue
                        sn = c["snippet"]
                        text = sn["textDisplay"].replace("\r", " ").replace("\n", " ").strip()
                        if not text:
                            continue
                        lang, method = detect_language(text)
                        writer.writerow({
                            "comment_id": cid,
                            "comment_text": text,
                            "publish_date": sn["publishedAt"],
                            "video_id": video_id,
                            "video_title": title,
                            "language": lang,
                            "language_method": method,
                            "like_count": sn.get("likeCount", 0)
                    })
                        seen.add(cid)
                        total += 1
                        added += 1
                        if total >= Target:
                            break
                    f.flush()
                    print(f"{video_id}: +{added}  (total {total}/{Target})")

    print(f"\nDone. {total} comments saved to {out_file}")

if __name__ == "__main__":
    main()





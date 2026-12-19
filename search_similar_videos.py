"""
Cross-Language Similar Video Grouper, Multi-Filter Engine & CLI for FYP-DataSet-main.

Groups semantically equivalent videos across:
  - ISL (Indian Sign Language)
  - BSL (British Sign Language)
  - DGS (German Sign Language — extra_videos, reference_videos, and SignDict videos)
  - GSL (Greek Sign Language)
  - LSF (French Sign Language)

Supports filtering by ANY combination of:
  - Word / number / alias (e.g. '1', 'one', '1 or one', 'accept', 'water')
  - Handedness (--handed one | two | two_sym | two_asym)
  - Language (--lang ISL BSL DGS GSL LSF)
  - Palm Orientation (--palm hampalml | hampalmu | ... | l | ul | u | ur | r | dr | d | dl)
  - Palm Behavior (--behavior steady | rotating | between | compound)
  - Contact (--contact touch | close | free)
  - Body Zone (--zone head | torso | neutral | hand)
  - Clean-only toggle (--clean-only: hides 0-byte, empty SiGML, and MD5 duplicates)
  - Export to CSV or JSON (--export filtered.csv / filtered.json)

Usage examples:
  python search_similar_videos.py one
  python search_similar_videos.py 1 --handed one
  python search_similar_videos.py accept --handed two
  python search_similar_videos.py --handed one --palm ur --clean-only
  python search_similar_videos.py --handed two --palm hampalmr --export two_handed_r.csv
  python search_similar_videos.py --rebuild --stats
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(ROOT_DIR, "FYP-DataSet-main")
INDEX_PATH = os.path.join(DATASET_DIR, "cross_language_similar_videos.json")

PALM_SHORT_TO_FULL = {
    "l": "hampalml",
    "ul": "hampalmul",
    "u": "hampalmu",
    "ur": "hampalmur",
    "r": "hampalmr",
    "dr": "hampalmdr",
    "d": "hampalmd",
    "dl": "hampalmdl",
}

NON_BSL_CONCEPT_WORDS = {
    1: "a little", 80: "cheat", 101: "branch", 116: "on foot", 151: "cinema",
    155: "clear", 158: "cupboard", 160: "coal", 177: "therefore", 185: "course",
    187: "courtyard", 190: "craftsman", 191: "ointment", 192: "create", 193: "crooked",
    194: "crossroads", 208: "day after tomorrow", 211: "debt", 222: "departure",
    226: "dictionary", 235: "disadvantage", 239: "disorder", 242: "distinguish",
    249: "doubt", 250: "drawing", 256: "drop", 267: "economy", 272: "election",
    273: "electric", 276: "employee", 278: "empty out", 293: "everyday", 302: "exit",
    303: "expense", 350: "four", 354: "fresh", 359: "full", 360: "fun", 369: "gentleman",
    401: "hang", 421: "hope", 455: "jump", 473: "work", 480: "law", 497: "liquid",
    499: "literature", 500: "live", 517: "make", 518: "gift", 524: "market", 528: "mayor",
    537: "threaten", 545: "miss", 557: "move", 558: "move house", 596: "nowhere",
    602: "obstacle", 610: "on top", 627: "painter", 652: "piece", 664: "pleasant",
    689: "protest", 695: "purpose", 697: "put", 708: "reach", 762: "season", 789: "signal",
    815: "somehow", 826: "source", 829: "spectator", 836: "stain", 845: "step",
    853: "storage", 916: "threat", 918: "throw", 931: "tools", 965: "unknown", 968: "up",
    974: "very", 988: "wash", 994: "way", 1036: "wound",
}

NUMBER_ALIASES = {
    "zero": ["0", "nil", "nought"],
    "one": ["1"],
    "two": ["2"],
    "three": ["3"],
    "four": ["4"],
    "five": ["5"],
    "six": ["6"],
    "seven": ["7"],
    "eight": ["8"],
    "nine": ["9"],
    "ten": ["10"],
    "eleven": ["11"],
    "twelve": ["12"],
    "thirteen": ["13"],
    "fourteen": ["14"],
    "fifteen": ["15"],
    "sixteen": ["16"],
    "seventeen": ["17"],
    "eighteen": ["18"],
    "nineteen": ["19"],
    "twenty": ["20"],
    "fifty": ["50"],
    "hundred": ["100", "one_hundred"],
    "two_hundred": ["200"],
    "seven_hundred": ["700"],
    "thousand": ["1000", "one_thousand"],
    "thousand_and_one": ["1001"],
    "one_lac": ["100000", "lakh"],
    "five_million": ["5000000"],
    "one_crore": ["10000000", "crore"],
    "first": ["1st"],
    "second": ["2nd"],
    "eleventh": ["11th"],
    "fifteenth": ["15th"],
    "twenty_first": ["21st"],
    "fiftieth": ["50th"],
    "hundredth": ["100th"],
}

EXTRA_CONCEPT_ALIASES = {
    "afraid": ["be_afraid", "fear", "scared"],
    "be_afraid": ["afraid", "scared"],
    "be_cold": ["cold"],
    "be_impressed": ["impressed", "impress"],
    "be_sleepy": ["sleepy"],
    "aeroplane": ["airplane", "plane", "aircraft"],
    "airplane": ["aeroplane", "plane"],
    "colour": ["color", "colours", "colors"],
    "centre": ["center"],
    "cinema": ["cinema_house", "movie_theater"],
    "everyday": ["every_day", "daily"],
    "good_luck": ["all_the_best"],
    "hello": ["hi", "greet"],
    "mobile_phone": ["mobile", "cellphone", "phone"],
    "organisation": ["organization"],
    "practise": ["practice"],
    "programme": ["program"],
    "quarrel": ["argue"],
    "railway": ["train", "rail"],
    "rubbish": ["garbage", "trash"],
    "shop": ["store"],
    "start": ["begin"],
    "switch_off": ["turn_off"],
    "turn_on": ["switch_on"],
    "take_a_bath": ["bath", "bathe"],
    "thank_you": ["thanks"],
    "think_about_smth": ["think_about", "think"],
    "throw_away": ["discard"],
    "tools": ["tool"],
    "travelling": ["travel", "traveling"],
}

HEAD_LOCS = {
    "hamhead", "hamheadtop", "hamforehead", "hameyes", "hamnose", "hamcheek",
    "hamear", "hamearlobe", "hamlips", "hammouth", "hamchin", "hamunderchin",
    "hamteeth", "hamtongue",
}
TORSO_LOCS = {
    "hamneck", "hamshoulders", "hamshouldertop", "hamchest", "hamstomach", "hambelowstomach",
}
HAND_LOCS = {
    "hampalm", "hamhandback", "hamwristback", "hamthumbside", "hampinkyside",
}
OTHER_LOCS = {
    "hamneutralspace", "hamupperarm", "hamelbow", "hamlowerarm", "hamlrat", "hamlrbeside",
}
ALL_LOCATION_TAGS = HEAD_LOCS | TORSO_LOCS | HAND_LOCS | OTHER_LOCS

HS_SET = {
    "hamfist", "hamflathand", "hamfinger2", "hamfinger23", "hamfinger23spread",
    "hamfinger2345", "hamcee12", "hamceeall", "hamceeopen", "hampinch12",
    "hampinchall", "hampinchopen", "hampinch12open",
}
HS_MOD_SET = {
    "hamthumboutmod", "hamthumbacrossmod", "hamthumbopenmod",
    "hamfingerbendmod", "hamfingerhookmod", "hamfingerstraightmod",
    "hamdoublebent", "hamdoublehooked",
}
ALL_HANDSHAPE_TAGS = HS_SET | HS_MOD_SET

ALL_ORIENTATION_TAGS = set(PALM_SHORT_TO_FULL.values())

MOVEMENT_EXACT_TAGS = {
    "hamwavy", "hamzigzag", "hamfingerplay", "hamnodding", "hamswinging",
    "hamtwisting", "hamstircw", "hamstirccw", "hamnomotion",
    "hamrepeatfromstart", "hamrepeatfromstartseveral", "hamrepeatcontinue",
    "hamrepeatcontinueseveral", "hamrepeatreverse",
    "hamlargemod", "hamsmallmod", "hamfast", "hamslow", "hamhalt",
}
TWO_HAND_COORD_TAGS = {
    "hamsymmlr", "hamsymmpar", "hamalternatingmotion", "hamparbegin",
    "hamtouch", "haminterlock", "hambrushing", "hamcrossed",
}

MODULE_KEYS = [
    "handshape",
    "orientation",
    "fingerdirection",
    "location",
    "movement_single",
    "movement_two_hand",
]


def is_movement_tag(t):
    return t.startswith(("hammove", "hamcircle", "hamarc")) or t in MOVEMENT_EXACT_TAGS


def extract_strict_module_tags_from_tokens(tags, hand_group):
    """Separates HamNoSys tokens strictly into the 6 non-overlapping modules."""
    mods = {k: [] for k in MODULE_KEYS}
    seen = {k: set() for k in MODULE_KEYS}

    def add(mod, tag):
        if tag and tag not in seen[mod]:
            seen[mod].add(tag)
            mods[mod].append(tag)

    par_stack = []
    for t in tags:
        if t == "hamparbegin":
            par_stack.append(False)
            if hand_group == "two_handed":
                add("movement_two_hand", t)
            continue
        elif t == "hamplus":
            if par_stack:
                par_stack[-1] = True
            continue
        elif t == "hamparend":
            if par_stack:
                par_stack.pop()
            continue

        is_dom = not any(par_stack)
        if t in ALL_HANDSHAPE_TAGS and is_dom:
            add("handshape", t)
        elif t in ALL_ORIENTATION_TAGS and is_dom:
            add("orientation", t)
        elif t.startswith("hamextfinger") and is_dom:
            add("fingerdirection", t)
        elif t in ALL_LOCATION_TAGS:
            add("location", t)
        elif is_movement_tag(t):
            if hand_group == "one_handed":
                add("movement_single", t)
            elif hand_group == "two_handed":
                add("movement_two_hand", t)
        elif t in TWO_HAND_COORD_TAGS and hand_group == "two_handed":
            add("movement_two_hand", t)

    return mods


AUGMENTATION_TYPES = [
    "crop_main_panel_upscale",
    "upscale_640x480",
    "background_replacement",
    "brightness_contrast",
    "color_hue_saturation",
    "gaussian_blur",
    "compression_artefacts",
    "sensor_noise",
    "scale_shift",
    "small_rotation",
    "speed_change",
    "start_end_trim",
    "frame_dropout",
    "occlusion_patch",
]

AUG_SHORT_NAMES = {
    "crop_main_panel_upscale": "crop_upscale",
    "upscale_640x480": "upscale_640x480",
    "background_replacement": "bg_replace",
    "brightness_contrast": "brightness_contrast",
    "color_hue_saturation": "color_jitter",
    "gaussian_blur": "gaussian_blur",
    "compression_artefacts": "compression",
    "sensor_noise": "sensor_noise",
    "scale_shift": "scale_shift",
    "small_rotation": "small_rotation",
    "speed_change": "speed_change",
    "start_end_trim": "start_end_trim",
    "frame_dropout": "frame_dropout",
    "occlusion_patch": "occlusion_patch",
}


def resolve_lang_video_relpath(lang, vf):
    """Resolves a video filename across original_videos/ or videos/."""
    for sub in ("original_videos", "videos"):
        cand = os.path.join(DATASET_DIR, lang, sub, vf)
        if os.path.exists(cand):
            return f"{lang}/{sub}/{vf}"
    return f"{lang}/original_videos/{vf}"


def format_title_word(canon_slug):
    """Formats canonical slug into clean Title_Case (e.g. 'one' -> 'One', 'good_morning' -> 'Good_Morning')."""
    return "_".join(part.capitalize() for part in canon_slug.split("_") if part)


def assign_clean_standardized_names(groups):
    """Assigns clean <Word>_<LANG>.<ext> names for originals and <Word>_<LANG>_aug_<type>.<ext> for augmented clips."""
    for canon, grp in groups.items():
        title_word = format_title_word(canon)
        for lg, items in grp["videos_by_language"].items():
            short_lg = "ASL" if lg == "ASL_WLASL" else lg
            originals = [it for it in items if not it.get("is_augmented")]
            augmented = [it for it in items if it.get("is_augmented")]

            n_orig = len(originals)
            for idx, it in enumerate(originals, start=1):
                ext = os.path.splitext(it.get("video_file", ".mp4"))[1] or ".mp4"
                if n_orig == 1:
                    it["standardized_name"] = f"{title_word}_{short_lg}{ext}"
                else:
                    it["standardized_name"] = f"{title_word}_{short_lg}_{idx}{ext}"

            aug_counts = Counter(it.get("augmentation_type") or "aug" for it in augmented)
            aug_seen = Counter()
            for it in augmented:
                ext = os.path.splitext(it.get("video_file", ".mp4"))[1] or ".mp4"
                atype = it.get("augmentation_type") or "aug"
                short_aug = AUG_SHORT_NAMES.get(atype, atype)
                aug_seen[atype] += 1
                if aug_counts[atype] == 1:
                    it["standardized_name"] = f"{title_word}_{short_lg}_aug_{short_aug}{ext}"
                else:
                    it["standardized_name"] = f"{title_word}_{short_lg}_aug_{short_aug}_{aug_seen[atype]}{ext}"

            grp["videos_by_language"][lg] = originals + augmented


def normalize_slug(text):
    """Converts any raw word/query into canonical snake_case naming convention."""
    s = str(text).strip().lower()
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"\([^)]*\)(?:#\d+)?", " ", s)
    s = s.replace("&", " and ")
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def extract_isl_aliases(raw_title):
    cleaned = re.sub(r"\[[^\]]*\]", " ", raw_title).strip()
    parts = [normalize_slug(p) for p in re.split(r"\bor\b", cleaned, flags=re.IGNORECASE)]
    return [p for p in parts if p]


def fast_file_signature(full_path):
    """Fast MD5 hash of file size + first/last 64KB + middle 64KB (exact for deduplication in <2s)."""
    if not os.path.exists(full_path):
        return None
    sz = os.path.getsize(full_path)
    if sz == 0:
        return "0BYTE"
    h = hashlib.md5()
    h.update(str(sz).encode("ascii"))
    with open(full_path, "rb") as f:
        if sz <= 262144:
            h.update(f.read())
        else:
            h.update(f.read(65536))
            f.seek(sz // 2)
            h.update(f.read(65536))
            f.seek(max(0, sz - 65536))
            h.update(f.read(65536))
    return h.hexdigest()


def parse_sigml_full(sigml_path):
    """Extracts all filterable phonological attributes from a .sigml file."""
    empty = {
        "has_sigml": False,
        "palm_orientation": None,
        "palm_seq": [],
        "palm_behavior": "unlabeled",
        "handshape": None,
        "ext_finger": None,
        "two_handed": "unknown",
        "hand_group": "unknown",
        "motion_type": "unknown",
        "contact_type": "unknown",
        "body_zone": "unknown",
    }
    if not sigml_path or not os.path.exists(sigml_path) or os.path.getsize(sigml_path) == 0:
        return empty
    with open(sigml_path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    tags = [
        t for t in re.findall(r"<([a-zA-Z0-9_]+)\s*/?>", txt)
        if t.startswith("ham") and t not in {"hamnosys_manual", "hamnosys_nonmanual", "hns_sign", "hamgestural_sign"}
    ]
    if not tags:
        return {**empty, "has_sigml": True, "palm_behavior": "empty_sigml"}

    par_stack = []
    dom_palms = []
    dom_ext = None
    dom_hs = None
    has_bimanual_plus = False
    in_replace = False
    has_rep_palm = False
    has_bet_palm = False
    prev_dom = None

    for t in tags:
        if t == "hamparbegin":
            par_stack.append(False)
        elif t == "hamplus":
            if par_stack:
                par_stack[-1] = True
                has_bimanual_plus = True
        elif t == "hamparend":
            if par_stack:
                par_stack.pop()
            in_replace = False
        elif t == "hamreplace" and not any(par_stack):
            in_replace = True
        else:
            if not any(par_stack):
                if t.startswith("hampalm") and t != "hampalm":
                    dom_palms.append(t)
                    if in_replace:
                        has_rep_palm = True
                    if prev_dom == "hambetween":
                        has_bet_palm = True
                elif dom_ext is None and t.startswith("hamextfinger"):
                    dom_ext = t
                elif dom_hs is None and t in HS_SET:
                    dom_hs = t
        if not any(par_stack):
            prev_dom = t

    seq = [x for i, x in enumerate(dom_palms) if i == 0 or x != dom_palms[i - 1]]
    if len(seq) == 0:
        pbeh = "missing_palm_tag"
    elif len(seq) == 1:
        pbeh = "steady_single"
    elif has_rep_palm:
        pbeh = "dynamic_rotating"
    elif has_bet_palm:
        pbeh = "static_halfstep_blend"
    else:
        pbeh = "compound"

    tset = set(tags)
    if "hamsymmlr" in tset or "hamsymmpar" in tset:
        handed = "two_handed_symmetric"
        hgroup = "two_handed"
    elif has_bimanual_plus:
        handed = "two_handed_asymmetric"
        hgroup = "two_handed"
    else:
        handed = "one_handed"
        hgroup = "one_handed"

    has_lin = any(t.startswith("hammove") for t in tags)
    has_circ = any(t.startswith(("hamcircle", "hamarc", "hamwavy", "hamzigzag")) for t in tags)
    has_wrist = any(t in {"hamfingerplay", "hamnodding", "hamswinging", "hamtwisting", "hamstircw", "hamstirccw", "hamreplace"} for t in tags)
    if has_lin and has_circ:
        motion = "curved_or_combined"
    elif has_lin:
        motion = "linear"
    elif has_circ:
        motion = "circular"
    elif has_wrist:
        motion = "wrist_or_finger"
    else:
        motion = "static_hold"

    if tset & {"hamtouch", "haminterlock", "hambrushing", "hamcrossed"}:
        contact = "touch"
    elif "hamclose" in tset:
        contact = "close"
    else:
        contact = "free_space"

    if tset & HEAD_LOCS:
        zone = "head_face"
    elif tset & TORSO_LOCS:
        zone = "torso"
    elif tset & HAND_LOCS:
        zone = "helper_hand"
    else:
        zone = "neutral_space"

    return {
        "has_sigml": True,
        "palm_orientation": seq[0] if seq else None,
        "palm_seq": seq,
        "palm_behavior": pbeh,
        "handshape": dom_hs,
        "ext_finger": dom_ext,
        "two_handed": handed,
        "hand_group": hgroup,
        "motion_type": motion,
        "contact_type": contact,
        "body_zone": zone,
        "modules": extract_strict_module_tags_from_tokens(tags, hgroup),
    }


def build_index():
    """Builds the unified cross-language concept & multi-filter video index."""
    alias_to_canonical = {}
    for canon, alist in NUMBER_ALIASES.items():
        alias_to_canonical[canon] = canon
        for a in alist:
            alias_to_canonical[normalize_slug(a)] = canon

    bsl_m = {int(x["concept_id"]): x for x in json.load(open(os.path.join(DATASET_DIR, "BSL", "bsl_dataset_manifest.json"), encoding="utf-8"))}
    gsl_m = {int(x["concept_id"]): x for x in json.load(open(os.path.join(DATASET_DIR, "GSL", "gsl_dataset_manifest.json"), encoding="utf-8"))}
    lsf_m = {int(x["concept_id"]): x for x in json.load(open(os.path.join(DATASET_DIR, "LSF", "lsf_dataset_manifest.json"), encoding="utf-8"))}
    dgs_gt = {int(r["concept_id"]): r for r in csv.DictReader(open(os.path.join(DATASET_DIR, "DGS", "dgs_ground_truth_labels.csv"), encoding="utf-8"))}

    dgs_vid_lookup = {}
    for sub in ("extra_videos", "reference_videos", "original_videos", "videos"):
        sdir = os.path.join(DATASET_DIR, "DGS", sub)
        if os.path.exists(sdir):
            for fn in os.listdir(sdir):
                if fn.lower().endswith(".mp4"):
                    dgs_vid_lookup[fn] = os.path.join("DGS", sub, fn).replace("\\", "/")

    groups = {}
    seen_sig_by_lang = defaultdict(set)

    def annotate_file_health(lang, rel_path):
        full_p = os.path.join(DATASET_DIR, rel_path.replace("/", os.sep))
        exists = os.path.exists(full_p)
        sz = os.path.getsize(full_p) if exists else 0
        sig = fast_file_signature(full_p) if exists else None
        is_dup = False
        if sig and sig != "0BYTE":
            if sig in seen_sig_by_lang[lang]:
                is_dup = True
            else:
                seen_sig_by_lang[lang].add(sig)
        return {
            "file_exists": exists,
            "is_corrupt_0byte": (exists and sz == 0),
            "is_duplicate_video": is_dup,
        }

    def get_or_create_group(canon_slug, display_word=None, concept_id=None):
        canon_slug = alias_to_canonical.get(canon_slug, canon_slug)
        if canon_slug not in groups:
            aliases = {canon_slug}
            if canon_slug in NUMBER_ALIASES:
                aliases.update(normalize_slug(x) for x in NUMBER_ALIASES[canon_slug])
            if canon_slug in EXTRA_CONCEPT_ALIASES:
                aliases.update(normalize_slug(x) for x in EXTRA_CONCEPT_ALIASES[canon_slug])
            groups[canon_slug] = {
                "canonical_name": canon_slug,
                "display_title": display_word or canon_slug.replace("_", " "),
                "dictasign_concept_ids": [],
                "aliases": sorted(aliases),
                "languages_present": [],
                "videos_by_language": defaultdict(list),
            }
        if concept_id is not None and concept_id not in groups[canon_slug]["dictasign_concept_ids"]:
            groups[canon_slug]["dictasign_concept_ids"].append(concept_id)
        return groups[canon_slug], canon_slug

    all_cids = sorted(set(bsl_m) | set(gsl_m) | set(lsf_m) | set(dgs_gt))
    dgs_german_stem_to_canon = {}

    for cid in all_cids:
        eng_word = bsl_m[cid]["concept_word"].strip() if cid in bsl_m else NON_BSL_CONCEPT_WORDS.get(cid, f"concept_{cid}")
        raw_slug = normalize_slug(eng_word)
        grp, canon = get_or_create_group(raw_slug, display_word=eng_word, concept_id=cid)
        if raw_slug not in grp["aliases"]:
            grp["aliases"].append(raw_slug)
        if canon.startswith("be_") and len(canon) > 3:
            short_adj = canon[3:]
            if short_adj not in grp["aliases"]:
                grp["aliases"].append(short_adj)

        if cid in bsl_m:
            bx = bsl_m[cid]
            vf, sf = bx["video_file"], bx["sigml_file"]
            rel_p = resolve_lang_video_relpath("BSL", vf)
            sig = parse_sigml_full(os.path.join(DATASET_DIR, "BSL", "sigml", sf))
            grp["videos_by_language"]["BSL"].append({
                "language": "BSL",
                "canonical_name": canon,
                "video_file": vf,
                "relative_path": rel_p,
                "sigml_file": sf,
                "sigml_rel_path": f"BSL/sigml/{sf}",
                "native_gloss": bx.get("gloss", ""),
                "concept_id": cid,
                "standardized_name": f"{canon}__BSL__{vf}",
                "is_augmented": False,
                "augmentation_type": None,
                **annotate_file_health("BSL", rel_p),
                **sig,
            })

        if cid in dgs_gt:
            dx = dgs_gt[cid]
            vf, sf = dx["video_file"], dx["sigml_file"]
            rel_p = dgs_vid_lookup.get(vf, f"DGS/extra_videos/{vf}")
            sig = parse_sigml_full(os.path.join(DATASET_DIR, "DGS", "sigml", sf))
            g_gloss = dx.get("gloss", "")
            g_clean = re.sub(r"[0-9$'_.-]+.*$", "", g_gloss).strip().lower()
            if len(g_clean) >= 3:
                dgs_german_stem_to_canon[g_clean] = canon
            grp["videos_by_language"]["DGS"].append({
                "language": "DGS",
                "canonical_name": canon,
                "video_file": vf,
                "relative_path": rel_p,
                "sigml_file": sf,
                "sigml_rel_path": f"DGS/sigml/{sf}",
                "native_gloss": g_gloss,
                "concept_id": cid,
                "standardized_name": f"{canon}__DGS__{vf}",
                "is_augmented": False,
                "augmentation_type": None,
                **annotate_file_health("DGS", rel_p),
                **sig,
            })

        if cid in gsl_m:
            gx = gsl_m[cid]
            vf, sf = gx["video_file"], gx["sigml_file"]
            rel_p = resolve_lang_video_relpath("GSL", vf)
            sig = parse_sigml_full(os.path.join(DATASET_DIR, "GSL", "sigml", sf))
            grp["videos_by_language"]["GSL"].append({
                "language": "GSL",
                "canonical_name": canon,
                "video_file": vf,
                "relative_path": rel_p,
                "sigml_file": sf,
                "sigml_rel_path": f"GSL/sigml/{sf}",
                "native_gloss": gx.get("gloss", ""),
                "concept_id": cid,
                "standardized_name": f"{canon}__GSL__{vf}",
                "is_augmented": False,
                "augmentation_type": None,
                **annotate_file_health("GSL", rel_p),
                **sig,
            })

        if cid in lsf_m:
            lx = lsf_m[cid]
            vf, sf = lx["video_file"], lx["sigml_file"]
            rel_p = resolve_lang_video_relpath("LSF", vf)
            sig = parse_sigml_full(os.path.join(DATASET_DIR, "LSF", "sigml", sf))
            grp["videos_by_language"]["LSF"].append({
                "language": "LSF",
                "canonical_name": canon,
                "video_file": vf,
                "relative_path": rel_p,
                "sigml_file": sf,
                "sigml_rel_path": f"LSF/sigml/{sf}",
                "native_gloss": lx.get("gloss", ""),
                "native_word_fr": lx.get("concept_word", ""),
                "concept_id": cid,
                "standardized_name": f"{canon}__LSF__{vf}",
                "is_augmented": False,
                "augmentation_type": None,
                **annotate_file_health("LSF", rel_p),
                **sig,
            })

    # DGS SignDict 500 unlabeled clips matched via German word stem
    sd500_path = os.path.join(DATASET_DIR, "DGS", "signdict_500_metadata.csv")
    if os.path.exists(sd500_path):
        for r in csv.DictReader(open(sd500_path, encoding="utf-8")):
            gword = r["word"].strip().lower()
            vf = r["filename"].strip()
            if gword in dgs_german_stem_to_canon:
                canon = dgs_german_stem_to_canon[gword]
                rel_p = resolve_lang_video_relpath("DGS", vf)
                groups[canon]["videos_by_language"]["DGS"].append({
                    "language": "DGS",
                    "canonical_name": canon,
                    "video_file": vf,
                    "relative_path": rel_p,
                    "sigml_file": None,
                    "sigml_rel_path": None,
                    "native_gloss": f"{r['word']} (SignDict)",
                    "concept_id": None,
                    "standardized_name": f"{canon}__DGS_SignDict__{vf}",
                    "is_augmented": False,
                    "augmentation_type": None,
                    **annotate_file_health("DGS", rel_p),
                    **parse_sigml_full(None),
                })

    alias_lookup = defaultdict(set)
    for canon, grp in groups.items():
        alias_lookup[canon].add(canon)
        for a in grp["aliases"]:
            alias_lookup[a].add(canon)
    for k, vlist in EXTRA_CONCEPT_ALIASES.items():
        ks = normalize_slug(k)
        for v in vlist:
            vs = normalize_slug(v)
            if ks in groups:
                alias_lookup[vs].add(ks)
            if vs in groups:
                alias_lookup[ks].add(vs)

    # Link ALL ISL videos (619 manifest + 92 testing + 6 raw .MOV)
    isl_manifest = {
        x["video_file"]: x["sigml_file"]
        for x in json.load(open(os.path.join(DATASET_DIR, "ISL", "isl_dataset_manifest.json"), encoding="utf-8"))
    }
    isl_all_videos = []
    for dp, _, fns in os.walk(os.path.join(DATASET_DIR, "ISL")):
        if os.path.basename(dp) == "sigml":
            continue
        for fn in sorted(fns):
            ext = os.path.splitext(fn)[1].lower()
            if ext in {".mp4", ".mov"}:
                full_p = os.path.join(dp, fn)
                rel_p = os.path.relpath(full_p, DATASET_DIR).replace("\\", "/")
                if "raw_sign_videos" in rel_p:
                    title = re.sub(r"^\d+\.\s*", "", os.path.basename(dp)).strip()
                else:
                    title = os.path.splitext(fn)[0]
                isl_all_videos.append((fn, rel_p, title))

    for fn, rel_p, title in isl_all_videos:
        parts = extract_isl_aliases(title)
        full_slug = normalize_slug(title)
        sf = isl_manifest.get(fn)
        sp = os.path.join(DATASET_DIR, "ISL", "sigml", sf) if sf else None
        sig = parse_sigml_full(sp)
        health = annotate_file_health("ISL", rel_p)

        matched_canons = set()
        for pt in parts:
            pt_c = alias_to_canonical.get(pt, pt)
            if pt_c in alias_lookup:
                matched_canons.update(alias_lookup[pt_c])
            elif pt_c.endswith("s") and len(pt_c) > 3 and pt_c[:-1] in alias_lookup:
                matched_canons.update(alias_lookup[pt_c[:-1]])

        if not matched_canons:
            primary = alias_to_canonical.get(parts[-1], parts[-1]) if parts else full_slug
            for pt in parts:
                if pt in alias_to_canonical:
                    primary = alias_to_canonical[pt]
                    break
            grp, canon = get_or_create_group(primary, display_word=title)
            matched_canons.add(canon)

        for canon in sorted(matched_canons):
            grp = groups[canon]
            for pt in parts + [full_slug]:
                if pt and pt not in grp["aliases"]:
                    grp["aliases"].append(pt)
                    alias_lookup[pt].add(canon)
            grp["videos_by_language"]["ISL"].append({
                "language": "ISL",
                "canonical_name": canon,
                "video_file": fn,
                "relative_path": rel_p,
                "sigml_file": sf,
                "sigml_rel_path": f"ISL/sigml/{sf}" if sf else None,
                "native_gloss": title,
                "standardized_name": f"{canon}__ISL__{fn.replace(' ', '_')}",
                "is_augmented": False,
                "augmentation_type": None,
                **health,
                **sig,
            })

    # Index DGS and GSL augmented videos from <LANG>/augmented_videos/<aug_type>/<video_file>
    for aug_lang in ("DGS", "GSL"):
        aug_root = os.path.join(DATASET_DIR, aug_lang, "augmented_videos")
        if not os.path.isdir(aug_root):
            continue
        extra_dirs = sorted(d for d in os.listdir(aug_root) if os.path.isdir(os.path.join(aug_root, d)) and d not in AUGMENTATION_TYPES)
        ordered_aug_types = [a for a in AUGMENTATION_TYPES if os.path.isdir(os.path.join(aug_root, a))] + extra_dirs
        for canon, grp in groups.items():
            orig_items = [it for it in grp["videos_by_language"].get(aug_lang, []) if not it.get("is_augmented")]
            for orig in orig_items:
                vf = orig.get("video_file")
                if not vf:
                    continue
                for atype in ordered_aug_types:
                    aug_full = os.path.join(aug_root, atype, vf)
                    if not os.path.exists(aug_full):
                        continue
                    aug_rel = f"{aug_lang}/augmented_videos/{atype}/{vf}"
                    aug_sz = os.path.getsize(aug_full)
                    aug_entry = dict(orig)
                    aug_entry.update({
                        "relative_path": aug_rel,
                        "is_augmented": True,
                        "augmentation_type": atype,
                        "source_video_path": orig.get("relative_path"),
                        "file_exists": True,
                        "is_corrupt_0byte": (aug_sz == 0),
                        "is_duplicate_video": False,
                    })
                    grp["videos_by_language"][aug_lang].append(aug_entry)

    LANG_ORDER = ["ISL", "BSL", "DGS", "GSL", "LSF"]
    FIVE_CORE = ["ISL", "BSL", "DGS", "GSL", "LSF"]

    final_groups = {}
    for canon in sorted(groups.keys()):
        grp = groups[canon]
        vbl = {lg: grp["videos_by_language"][lg] for lg in LANG_ORDER if grp["videos_by_language"].get(lg)}
        grp["videos_by_language"] = vbl
        grp["languages_present"] = [lg for lg in LANG_ORDER if lg in vbl]
        grp["core_5_languages_present"] = [lg for lg in FIVE_CORE if lg in vbl]
        grp["num_core_5_languages"] = len(grp["core_5_languages_present"])
        grp["total_videos"] = sum(len(v) for v in vbl.values())
        grp["aliases"] = sorted(set(grp["aliases"]))
        final_groups[canon] = grp

    assign_clean_standardized_names(final_groups)

    payload = {
        "naming_convention": "<Word>_<LANG>.<ext> (originals) and <Word>_<LANG>_aug_<type>.<ext> (augmented)",
        "augmentation_types": sorted({
            it["augmentation_type"]
            for g in final_groups.values()
            for items in g["videos_by_language"].values()
            for it in items
            if it.get("augmentation_type")
        }),
        "total_concept_groups": len(final_groups),
        "groups_spanning_all_5_core_languages": sum(1 for g in final_groups.values() if g["num_core_5_languages"] == 5),
        "groups_spanning_4_plus_core_languages": sum(1 for g in final_groups.values() if g["num_core_5_languages"] >= 4),
        "groups_spanning_2_plus_core_languages": sum(1 for g in final_groups.values() if g["num_core_5_languages"] >= 2),
        "groups": final_groups,
    }
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


def sync_augmented_videos_into_groups(groups):
    """Refreshes DGS and GSL augmented_videos/<aug_type>/ entries and resolves original_videos paths."""
    for canon, grp in groups.items():
        for lg, items in grp["videos_by_language"].items():
            cleaned = []
            for it in items:
                if it.get("is_augmented"):
                    continue
                it.setdefault("is_augmented", False)
                it.setdefault("augmentation_type", None)
                rel_p = it.get("relative_path", "")
                if rel_p:
                    full_p = os.path.join(DATASET_DIR, rel_p.replace("/", os.sep))
                    if not os.path.exists(full_p) and "/videos/" in rel_p:
                        alt_rel = rel_p.replace("/videos/", "/original_videos/", 1)
                        if os.path.exists(os.path.join(DATASET_DIR, alt_rel.replace("/", os.sep))):
                            it["relative_path"] = alt_rel
                            it["file_exists"] = True
                cleaned.append(it)
            grp["videos_by_language"][lg] = cleaned

    for aug_lang in ("DGS", "GSL"):
        aug_root = os.path.join(DATASET_DIR, aug_lang, "augmented_videos")
        if not os.path.isdir(aug_root):
            continue
        extra_dirs = sorted(d for d in os.listdir(aug_root) if os.path.isdir(os.path.join(aug_root, d)) and d not in AUGMENTATION_TYPES)
        ordered_aug_types = [a for a in AUGMENTATION_TYPES if os.path.isdir(os.path.join(aug_root, a))] + extra_dirs
        for canon, grp in groups.items():
            orig_items = [it for it in grp["videos_by_language"].get(aug_lang, []) if not it.get("is_augmented")]
            for orig in orig_items:
                vf = orig.get("video_file")
                if not vf:
                    continue
                for atype in ordered_aug_types:
                    aug_full = os.path.join(aug_root, atype, vf)
                    if not os.path.exists(aug_full):
                        continue
                    aug_rel = f"{aug_lang}/augmented_videos/{atype}/{vf}"
                    aug_sz = os.path.getsize(aug_full)
                    aug_entry = dict(orig)
                    aug_entry.update({
                        "relative_path": aug_rel,
                        "is_augmented": True,
                        "augmentation_type": atype,
                        "source_video_path": orig.get("relative_path"),
                        "file_exists": True,
                        "is_corrupt_0byte": (aug_sz == 0),
                        "is_duplicate_video": False,
                    })
                    grp["videos_by_language"][aug_lang].append(aug_entry)

    for grp in groups.values():
        grp["total_videos"] = sum(len(v) for v in grp["videos_by_language"].values())

    assign_clean_standardized_names(groups)


def refresh_index_from_existing():
    """Updates existing cross_language_similar_videos.json with augmented videos and standardized names."""
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        payload = json.load(f)
    groups = payload["groups"]
    sync_augmented_videos_into_groups(groups)
    payload["naming_convention"] = "<Word>_<LANG>.<ext> (originals) and <Word>_<LANG>_aug_<type>.<ext> (augmented)"
    payload["augmentation_types"] = sorted({
        it["augmentation_type"]
        for g in groups.values()
        for items in g["videos_by_language"].values()
        for it in items
        if it.get("augmentation_type")
    })
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


def load_index(force_rebuild=False):
    if force_rebuild or not os.path.exists(INDEX_PATH):
        bsl_manifest = os.path.join(DATASET_DIR, "BSL", "bsl_dataset_manifest.json")
        if os.path.exists(bsl_manifest):
            return build_index()
        if os.path.exists(INDEX_PATH):
            return refresh_index_from_existing()
        return build_index()
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def video_matches_filters(
    item,
    languages=None,
    handed=None,
    module=None,
    module_tag=None,
    handshape=None,
    ext_finger=None,
    palm=None,
    palm_behavior=None,
    motion=None,
    contact=None,
    zone=None,
    clean_only=False,
    include_augmented=True,
    aug_type=None,
):
    """Returns True if a single video entry satisfies all active filters."""
    is_aug = bool(item.get("is_augmented"))
    if not include_augmented and is_aug:
        return False
    if aug_type and aug_type != "all":
        at_norm = aug_type.lower()
        if at_norm == "original":
            if is_aug:
                return False
        elif at_norm == "augmented_only":
            if not is_aug:
                return False
        else:
            wanted_types = {x.strip().lower() for x in str(aug_type).split(",") if x.strip() and x.strip() != "all"}
            item_at = (item.get("augmentation_type") or "").lower()
            item_short = AUG_SHORT_NAMES.get(item_at, item_at).lower()
            if item_at not in wanted_types and item_short not in wanted_types:
                return False
    if languages and item.get("language") not in languages:
        return False
    if clean_only:
        if item.get("is_corrupt_0byte") or item.get("is_duplicate_video"):
            return False
        if not item.get("palm_orientation") or item.get("palm_behavior") in {"empty_sigml", "missing_palm_tag", "unlabeled"}:
            return False
    if handed and handed != "all":
        h = handed.lower()
        if h in {"one", "one_handed", "single"}:
            if item.get("hand_group") != "one_handed":
                return False
        elif h in {"two", "two_handed"}:
            if item.get("hand_group") != "two_handed":
                return False
        elif h in {"two_sym", "two_handed_symmetric", "symmetric", "sym"}:
            if item.get("two_handed") != "two_handed_symmetric":
                return False
        elif h in {"two_asym", "two_handed_asymmetric", "asymmetric", "asym"}:
            if item.get("two_handed") != "two_handed_asymmetric":
                return False
    if module and module != "all":
        mods = item.get("modules") or {}
        mod_list = module if isinstance(module, (list, tuple, set)) else [x.strip() for x in str(module).split(",") if x.strip() and x.strip() != "all"]
        for m in mod_list:
            if not mods.get(m):
                return False
        if module_tag and module_tag != "all":
            tag_list = module_tag if isinstance(module_tag, (list, tuple, set)) else [x.strip() for x in str(module_tag).split(",") if x.strip() and x.strip() != "all"]
            if tag_list:
                # Support both 'module:tag' pairs (AND across modules, OR within same module) and plain tag names
                by_mod = defaultdict(set)
                plain_tags = set()
                for entry in tag_list:
                    if ":" in entry and entry.split(":", 1)[0] in MODULE_KEYS:
                        mk, tv = entry.split(":", 1)
                        by_mod[mk].add(tv)
                    else:
                        plain_tags.add(entry)
                for mk, wanted in by_mod.items():
                    if not (set(mods.get(mk, [])) & wanted):
                        return False
                if plain_tags:
                    pool = set()
                    for m in mod_list:
                        pool.update(mods.get(m, []))
                    if not (pool & plain_tags):
                        return False
    if handshape and handshape != "all":
        hs_norm = handshape.lower() if handshape.lower().startswith("ham") else f"ham{handshape.lower()}"
        if (item.get("handshape") or "").lower() != hs_norm:
            return False
    if ext_finger and ext_finger != "all":
        ef_norm = ext_finger.lower() if ext_finger.lower().startswith("hamextfinger") else f"hamextfinger{ext_finger.lower()}"
        if (item.get("ext_finger") or "").lower() != ef_norm:
            return False
    if palm and palm != "all":
        p_norm = PALM_SHORT_TO_FULL.get(palm.lower(), palm.lower())
        if item.get("palm_orientation") != p_norm:
            return False
    if palm_behavior and palm_behavior != "all":
        bmap = {
            "steady": "steady_single",
            "steady_single": "steady_single",
            "rotating": "dynamic_rotating",
            "dynamic_rotating": "dynamic_rotating",
            "between": "static_halfstep_blend",
            "static_halfstep_blend": "static_halfstep_blend",
            "compound": "compound",
        }
        target_b = bmap.get(palm_behavior.lower(), palm_behavior.lower())
        if item.get("palm_behavior") != target_b:
            return False
    if motion and motion != "all":
        mmap = {
            "linear": "linear",
            "curved": "curved_or_combined",
            "curved_or_combined": "curved_or_combined",
            "circular": "circular",
            "wrist": "wrist_or_finger",
            "wrist_or_finger": "wrist_or_finger",
            "static": "static_hold",
            "static_hold": "static_hold",
        }
        if item.get("motion_type") != mmap.get(motion.lower(), motion.lower()):
            return False
    if contact and contact != "all":
        cmap = {"touch": "touch", "close": "close", "free": "free_space", "free_space": "free_space"}
        if item.get("contact_type") != cmap.get(contact.lower(), contact.lower()):
            return False
    if zone and zone != "all":
        zmap = {
            "head": "head_face", "head_face": "head_face",
            "torso": "torso",
            "neutral": "neutral_space", "neutral_space": "neutral_space",
            "hand": "helper_hand", "helper_hand": "helper_hand",
        }
        if item.get("body_zone") != zmap.get(zone.lower(), zone.lower()):
            return False
    return True


def filter_videos(
    query=None,
    index_data=None,
    languages=None,
    handed=None,
    module=None,
    module_tag=None,
    handshape=None,
    ext_finger=None,
    palm=None,
    palm_behavior=None,
    motion=None,
    contact=None,
    zone=None,
    clean_only=False,
    only_5lang=False,
    include_augmented=True,
    aug_type=None,
):
    """
    Unified word + multi-attribute filter engine.
    If `query` is provided, narrows to matching concept group(s) first, then filters videos inside them.
    If `query` is empty/None, filters across ALL 1,426 concept groups!
    """
    if index_data is None:
        index_data = load_index()
    groups = index_data["groups"]
    lang_set = {x.upper() for x in languages} if languages else None

    if query and query.strip():
        q_slug = normalize_slug(query)
        q_parts = extract_isl_aliases(query)
        candidates = [q_slug] + [p for p in q_parts if p != q_slug]

        matched_groups = []
        seen = set()
        match_type = "exact"

        for cand in candidates:
            if cand in groups and cand not in seen:
                matched_groups.append(groups[cand])
                seen.add(cand)
            for canon, grp in groups.items():
                if canon not in seen and cand in grp["aliases"]:
                    matched_groups.append(grp)
                    seen.add(canon)

        if not matched_groups:
            match_type = "stem"
            for cand in candidates:
                stems = {cand.rstrip("s"), cand + "s"}
                for canon, grp in groups.items():
                    if canon not in seen and (stems & set(grp["aliases"])):
                        matched_groups.append(grp)
                        seen.add(canon)

        if not matched_groups:
            match_type = "partial"
            for canon, grp in groups.items():
                if q_slug and (q_slug in canon or any(q_slug in a for a in grp["aliases"])):
                    matched_groups.append(grp)
            matched_groups.sort(key=lambda g: (-g["num_core_5_languages"], g["canonical_name"]))
    else:
        match_type = "all"
        matched_groups = list(groups.values())
        if only_5lang:
            matched_groups = [g for g in matched_groups if g["num_core_5_languages"] == 5]

    filtered_groups = []
    flat_videos = []
    for grp in matched_groups:
        vbl_out = {}
        for lg, items in grp["videos_by_language"].items():
            kept = [
                it for it in items
                if video_matches_filters(
                    it,
                    languages=lang_set,
                    handed=handed,
                    module=module,
                    module_tag=module_tag,
                    handshape=handshape,
                    ext_finger=ext_finger,
                    palm=palm,
                    palm_behavior=palm_behavior,
                    motion=motion,
                    contact=contact,
                    zone=zone,
                    clean_only=clean_only,
                    include_augmented=include_augmented,
                    aug_type=aug_type,
                )
            ]
            if kept:
                vbl_out[lg] = kept
                flat_videos.extend(kept)
        if vbl_out:
            filtered_groups.append({
                "canonical_name": grp["canonical_name"],
                "display_title": grp["display_title"],
                "aliases": grp["aliases"],
                "num_core_5_languages_total": grp["num_core_5_languages"],
                "matched_languages": list(vbl_out.keys()),
                "matched_video_count": sum(len(v) for v in vbl_out.values()),
                "videos_by_language": vbl_out,
            })

    return {
        "query": query or "",
        "match_type": match_type,
        "total_groups_matched": len(filtered_groups),
        "total_videos_matched": len(flat_videos),
        "groups": filtered_groups,
        "videos": flat_videos,
    }


def export_filtered(videos, out_path):
    """Exports filtered video list to CSV or JSON."""
    if out_path.lower().endswith(".json"):
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(videos, f, indent=2, ensure_ascii=False)
    else:
        fields = [
            "canonical_name", "language", "video_file", "relative_path",
            "standardized_name", "hand_group", "two_handed",
            "palm_orientation", "palm_behavior", "handshape", "ext_finger",
            "motion_type", "contact_type", "body_zone",
            "sigml_file", "is_duplicate_video", "is_corrupt_0byte",
        ]
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for v in videos:
                w.writerow(v)
    print(f"Exported {len(videos)} videos to {out_path}")


def print_filtered_result(res, max_groups=15):
    print(
        f"\nQuery: '{res['query'] or '*ALL*'}' | Match: {res['match_type'].upper()} | "
        f"Groups: {res['total_groups_matched']} | Videos: {res['total_videos_matched']}"
    )
    print("=" * 112)
    if not res["groups"]:
        print("No videos matched your active filters.")
        return
    for grp in res["groups"][:max_groups]:
        print(
            f"Word: {grp['canonical_name']}  |  Aliases: {', '.join(grp['aliases'][:6])}  |  "
            f"Matched: {grp['matched_video_count']} video(s) across {', '.join(grp['matched_languages'])}"
        )
        print("-" * 112)
        print(f"{'Standardized Name':<26} | {'Lang':<9} | {'Handedness':<21} | {'Palm':<10} | {'Video Path in FYP-DataSet-main'}")
        print("-" * 112)
        for lg, items in grp["videos_by_language"].items():
            for it in items:
                palm = it.get("palm_orientation") or "unlabeled"
                if len(it.get("palm_seq") or []) > 1:
                    palm = "->".join(x.replace("hampalm", "") for x in it["palm_seq"])
                flags = []
                if it.get("is_corrupt_0byte"):
                    flags.append("0-BYTE")
                if it.get("is_duplicate_video"):
                    flags.append("DUP")
                fstr = f" [{','.join(flags)}]" if flags else ""
                print(
                    f"{it.get('standardized_name',''):<26} | {lg:<9} | {it.get('two_handed','?'):<21} | {palm:<10} | "
                    f"{it['relative_path']}{fstr}"
                )
        print("=" * 112)
    if len(res["groups"]) > max_groups:
        print(f"... showing first {max_groups} of {len(res['groups'])} groups (use --export out.csv to save all {res['total_videos_matched']} videos).")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Search & multi-filter sign videos across ISL, BSL, DGS, GSL, LSF.")
    parser.add_argument("query", nargs="?", default=None, help="Word or number (e.g. '1', 'one', 'accept'). Omit to filter entire dataset.")
    parser.add_argument("--handed", choices=["all", "one", "two", "two_sym", "two_asym"], default="all", help="Filter by handedness")
    parser.add_argument("--lang", nargs="+", help="Filter by languages (e.g. --lang ISL BSL DGS GSL LSF)")
    parser.add_argument("--module", choices=["all"] + MODULE_KEYS, default="all", help="Filter by HamNoSys module")
    parser.add_argument("--module-tag", default="all", help="Filter by exact tag strictly belonging to --module")
    parser.add_argument("--handshape", default="all", help="Filter by base handshape (e.g. flathand, fist, finger2, ceeall, pinch12)")
    parser.add_argument("--ext-finger", default="all", help="Filter by extended finger direction (e.g. u, o, l, ul, uo, ol, d)")
    parser.add_argument("--palm", default="all", help="Filter by palm tag (e.g. hampalml or short 'l','ul','u','ur','r','dr','d','dl')")
    parser.add_argument("--behavior", choices=["all", "steady", "rotating", "between", "compound"], default="all", help="Filter by sign dynamics")
    parser.add_argument("--motion", choices=["all", "linear", "curved", "circular", "wrist", "static"], default="all", help="Filter by movement type")
    parser.add_argument("--contact", choices=["all", "touch", "close", "free"], default="all", help="Filter by contact type")
    parser.add_argument("--zone", choices=["all", "head", "torso", "neutral", "hand"], default="all", help="Filter by body signing zone")
    parser.add_argument("--clean-only", action="store_true", help="Exclude 0-byte, unlabeled, empty-SiGML, and duplicate videos")
    parser.add_argument("--only-5lang", action="store_true", help="Restrict to the 289 words shared across all 5 languages")
    parser.add_argument("--no-augmented", action="store_true", help="Exclude augmented videos and show originals only")
    parser.add_argument("--aug-type", default="all", help="Filter by augmentation type (e.g. gaussian_blur, color_hue_saturation, original, augmented_only)")
    parser.add_argument("--export", help="Export filtered video list to .csv or .json")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of master index JSON")
    parser.add_argument("--stats", action="store_true", help="Show dataset-wide grouping stats")
    args = parser.parse_args()

    idx = load_index(force_rebuild=args.rebuild)

    if args.stats:
        print(f"Master Index : {INDEX_PATH}")
        print(f"Total Groups : {idx['total_concept_groups']} (All-5-Lang: {idx['groups_spanning_all_5_core_languages']}, 4+: {idx['groups_spanning_4_plus_core_languages']})")
        if not any([args.query, args.handed != "all", args.lang, args.module != "all", args.handshape != "all", args.ext_finger != "all", args.palm != "all", args.behavior != "all", args.motion != "all", args.contact != "all", args.zone != "all", args.export]):
            return

    res = filter_videos(
        query=args.query,
        index_data=idx,
        languages=args.lang,
        handed=args.handed,
        module=args.module,
        module_tag=args.module_tag,
        handshape=args.handshape,
        ext_finger=args.ext_finger,
        palm=args.palm,
        palm_behavior=args.behavior,
        motion=args.motion,
        contact=args.contact,
        zone=args.zone,
        clean_only=args.clean_only,
        only_5lang=args.only_5lang,
        include_augmented=(not args.no_augmented),
        aug_type=args.aug_type,
    )
    print_filtered_result(res)
    if args.export:
        export_filtered(res["videos"], args.export)


if __name__ == "__main__":
    main()

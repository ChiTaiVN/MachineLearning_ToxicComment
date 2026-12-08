import re
import unicodedata
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


# PHẦN A TIỀN XỬ LÝ
KY_TU_AN = re.compile("[­​‌‍⁠﻿︎️\U0001F3FB-\U0001F3FF♀♂]")
DAU_THANH = {
    "òa": "oà", "óa": "oá", "ỏa": "oả", "õa": "oã", "ọa": "oạ",
    "òe": "oè", "óe": "oé", "ỏe": "oẻ", "õe": "oẽ", "ọe": "oẹ",
    "ùy": "uỳ", "úy": "uý", "ủy": "uỷ", "ũy": "uỹ", "ụy": "uỵ",
}
_DAU_THANH_RE = re.compile("|".join(DAU_THANH))

EMOJI = "\U0001F000-\U0001FAFF☀-➿⌀-⏿⬀-⯿"
EMOJI_RE = re.compile(f"[{EMOJI}]")

NHOM_EMOJI = {
    "_emo_cuoi_":  "😂🤣😆😁😀😃😄😅😹😝😜😛🤪😋☺😊🙂🙃😌😉🤭😗😙😚😇🤗😏",
    "_emo_thich_": "❤♥💕💖💗💓💞💘😍🥰😘👍👏👌💯🔥🌹😎🤩🙏",
    "_emo_buon_":  "😢😭😞😔🥺💔😿😥😓😩😫😪☹🙁😕😣🤧",
    "_emo_gian_":  "😡😠🤬👿💢😤",
    "_emo_che_":   "🤮🤢💩🖕🙄😒😑😐🤡🤦🤷😶🥴😬🤔",
}
_EMOJI_NHOM = {e: tok for tok, chars in NHOM_EMOJI.items() for e in chars}

EMOTICON = [
    (re.compile(r"(?<!\w)(?:[:;=8]-?[)\]}d>]+|[:;=]-?p\b|\^[_.]?\^|:v+\b|=v+\b|xd+\b)"), " _emo_cuoi_ "),
    (re.compile(r"(?<!\w)(?:[:;=]'?-?[(\[{<]+|t_t|t\.t|-_-)"), " _emo_buon_ "),
    (re.compile(r"<3+"), " _emo_tim_ "),
]

# Tiếng cười: haha, hahaa, hihi, hehe, kkk, kaka, hoho ... -> "haha"
TIENG_CUOI = re.compile(r"(?<!\w)(?:(?:h[aeiouô]){2,}h?\w*|k{2,}|(?:k[ae]){2,}\w*)(?!\w)")

# Né kiểm duyệt bằng ký hiệu chen giữa: l*n, đ*t, c.c, ch!ch, f*ck ...
NE_KIEM_DUYET = [
    (re.compile(r"(?<!\w)l[\*\.\-_@#]+n(?!\w)"), " lồn "),
    (re.compile(r"(?<!\w)[đd][\*\.\-_@#!]+t(?!\w)"), " địt "),
    (re.compile(r"(?<!\w)c[\*\.\-_@#]+c(?!\w)"), " cặc "),
    (re.compile(r"(?<!\w)ch[!\*\.]+ch(?!\w)"), " chịch "),
    (re.compile(r"(?<!\w)[đd][\.\*]m(?!\w)"), " đm "),
    (re.compile(r"(?<!\w)f[\*u]+ck\w*"), " fuck "),
]

# Teencode / viết tắt THÔNG THƯỜNG (không tục tĩu). Chỉ đưa vào những dạng ít mơ hồ.
# (Đã loại "tr" vì vừa là "trời" vừa là "triệu"; đã loại "địch" khỏi họ "địt" vì làm hỏng từ "vô địch".)
TEENCODE = {
    # không
    "ko": "không", "kg": "không", "kh": "không", "hok": "không", "hk": "không", "hông": "không",
    "khum": "không", "khong": "không", "k0": "không",
    # được, với, người ...
    "dc": "được", "đc": "được", "dk": "được", "đk": "được", "dx": "được", "đx": "được",
    "vs": "với", "ng": "người", "ngta": "người ta", "mn": "mọi người", "mng": "mọi người",
    "ae": "anh em", "ace": "anh chị em", "ny": "người yêu", "ck": "chồng", "vk": "vợ",
    "mk": "mình", "mik": "mình", "mjk": "mình", "mih": "mình",
    # trạng từ, từ nối
    "trc": "trước", "lun": "luôn", "iu": "yêu", "thui": "thôi", "thoy": "thôi", "hoy": "thôi",
    "cx": "cũng", "cũg": "cũng", "ms": "mới", "wa": "quá", "ik": "đi", "bik": "biết", "bít": "biết",
    "bjo": "bây giờ", "nhìu": "nhiều", "nhiu": "nhiều", "đag": "đang", "dag": "đang", "ntn": "như thế nào",
    "oi": "ơi", "ns": "nói", "nt": "nhắn tin", "ib": "nhắn tin", "inbox": "nhắn tin",
    "đt": "điện thoại", "sđt": "số điện thoại", "cmt": "bình luận", "ad": "admin",
    # đồng ý, cảm ơn, xin lỗi
    "oke": "ok", "okie": "ok", "okela": "ok", "uk": "ừ", "uh": "ừ", "ukm": "ừ",
    "tks": "cảm ơn", "thanks": "cảm ơn", "thank": "cảm ơn", "sr": "xin lỗi", "sorry": "xin lỗi",
    # địa danh, tổ chức hay viết tắt
    "vn": "việt nam", "tq": "trung quốc", "hcm": "hồ chí minh", "sg": "sài gòn", "tp": "thành phố",
    "fb": "facebook", "cđm": "cộng đồng mạng", "cdm": "cộng đồng mạng",
    "cs": "cộng sản", "đcs": "đảng cộng sản", "dcs": "đảng cộng sản",
}

# Từ tục tĩu: mỗi "họ" gồm dạng chuẩn rút gọn, dạng đầy đủ và các biến thể gặp trong dữ liệu.
#   cfg tuc_tiu = "rut_gon": mọi biến thể -> dạng chuẩn rút gọn (vd. dm, dkm -> đm / đcm)
#   cfg tuc_tiu = "day_du" : mọi biến thể -> dạng viết đầy đủ (vd. dm -> địt mẹ)
HO_TUC_TIU = [
    # (dạng rút gọn chuẩn, dạng đầy đủ, [biến thể])
    ("đm",   "địt mẹ",          ["đm", "dm", "đmé", "dme", "đmẹ", "dmẹ"]),
    ("đmm",  "địt mẹ mày",      ["đmm", "dmm"]),
    ("đcm",  "địt con mẹ",      ["đcm", "dcm", "đkm", "dkm", "đkmm", "dkmm", "đcmm", "dcmm"]),
    ("vl",   "vãi lồn",         ["vl", "vler", "vlin", "vloz", "vlon"]),
    ("vcl",  "vãi cả lồn",      ["vcl", "vkl", "vcc"]),
    ("cc",   "cặc",             ["cc", "cak", "cặk"]),
    ("cl",   "cái lồn",         ["cl"]),
    ("clm",  "cái lồn mẹ",      ["clm"]),
    ("cmm",  "con mẹ mày",      ["cmm"]),
    ("cmn",  "con mẹ nó",       ["cmn"]),
    ("cmnr", "con mẹ nó rồi",   ["cmnr"]),
    ("clgt", "cái lồn gì thế",  ["clgt"]),
    ("lồn",  "lồn",             ["lol", "loz", "lìn", "lòn", "lone"]),
    ("đéo",  "đéo",             ["deo", "éo", "đếch", "đek", "dek", "đél", "đếk"]),
    ("địt",  "địt",             ["djt", "đjt", "dit", "đit"]),
    ("đb",   "đầu buồi",        ["đb"]),
    ("sml",  "sấp mặt lồn",     ["sml"]),
    ("fuck", "fuck",            ["fck", "fuk", "wtf"]),
]
TUC_TIU = {
    "rut_gon": {bt: rg for rg, dd, bts in HO_TUC_TIU for bt in bts},
    "day_du":  {bt: dd for rg, dd, bts in HO_TUC_TIU for bt in bts},
}

# Chữ cái đơn – Rất mơ hồ ("m" có thể là mày/mình/mét), nên tách riêng để thử nghiệm bật/tắt
CHU_DON = {"k": "không", "v": "vậy", "z": "vậy", "r": "rồi", "j": "gì", "m": "mày", "t": "tao",
           "e": "em", "a": "anh", "b": "bạn", "s": "sao", "h": "giờ", "l": "lồn"}

# Danh sách stopword tiếng Việt tiêu biểu (hư từ + đại từ thường gặp trong các danh sách stopword phổ biến).
# Chỉ dùng để làm thí nghiệm so sánh "xoá stopword".
STOPWORDS = set("""
và của là thì mà các những này đó được có cho với như để trong khi nhưng cũng đã đang sẽ rồi lại nên vì nếu
thế vậy ra vào lên xuống đi đến từ theo về bị rất quá lắm nữa chỉ còn mới vẫn đều hơn nhất ai gì nào đâu sao
tôi tao mày nó họ chúng ta mình bạn anh chị em ông bà cô chú bác con cái người một hai cả
à ạ ơi nhé nha nhỉ hả chứ đấy đây kia ấy thôi luôn hay hoặc tại do bởi cùng mọi
""".split())

# Tham khảo AI
# 2. CẤU HÌNH: mỗi bước có thể bật/tắt để làm thí nghiệm đo tác dụng
# Cấu hình được chọn bằng thí nghiệm ở mục 3.2 của notebook
CAU_HINH_DAY_DU = dict(
    co_ban=True,       # viết thường + bỏ ký tự đặc biệt/dấu câu
    unicode=True,      # chuẩn hoá NFC + xoá ký tự ẩn
    dau_thanh=True,    # thống nhất kiểu đặt dấu thanh
    url_so=True,       # URL -> _url_, @tên -> _mention_, số -> _so_
    giu_so=False,      # giữ nguyên các con số thay vì thay bằng _so_
    emoji="nhom",      # "xoa" | "token" (mỗi emoji là 1 token) | "nhom" (gom theo nhóm cảm xúc)
    lap_ky_tu=True,    # "nguuuu" -> "ngu", "hahaha"/"kkk" -> "haha"
    teencode=True,     
    tuc_tiu="day_du",  # False | "rut_gon" | "day_du" ; kèm xử lý né kiểm duyệt (l*n, đ*t ...)
    chu_don=False,     # chuẩn hoá chữ cái đơn (k, m, v ...) – mơ hồ, thí nghiệm cho kết quả không rõ nên không dùng
    stopword=False,    # xoá stopword – thí nghiệm cho thấy làm GIẢM kết quả nên không dùng
)

# Dùng làm điểm xuất phát cho thí nghiệm thêm dần từng bước
CAU_HINH_TAT = dict(co_ban=False, unicode=False, dau_thanh=False, url_so=False, giu_so=False, emoji="xoa",
                    lap_ky_tu=False, teencode=False, tuc_tiu=False, chu_don=False, stopword=False)


# 3. TỪNG BƯỚC LÀM SẠCH
def chuan_hoa_unicode(s):
    s = unicodedata.normalize("NFC", s)
    return KY_TU_AN.sub("", s)


def thong_nhat_dau_thanh(s):
    return _DAU_THANH_RE.sub(lambda m: DAU_THANH[m.group(0)], s)


def thay_url_mention(s):
    s = re.sub(r"https?://\S+|www\.\S+|\S+\.(?:com|vn|net|org|be|ly|info)(?:/\S*)?\b|\S*comment_id=\S*", " _url_ ", s)
    return re.sub(r"@\w+", " _mention_ ", s)


def thay_so(s):
    return re.sub(r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)", " _so_ ", s)


def xu_ly_ne_kiem_duyet(s):
    for pat, rep in NE_KIEM_DUYET:
        s = pat.sub(rep, s)
    return s


def xu_ly_emoticon(s, che_do):
    for pat, rep in EMOTICON:
        s = pat.sub(rep if che_do != "xoa" else " ", s)
    return s


def xu_ly_emoji(s, che_do):
    if che_do == "xoa":
        return EMOJI_RE.sub(" ", s)
    if che_do == "nhom":
        s = EMOJI_RE.sub(lambda m: " " + _EMOJI_NHOM.get(m.group(0), "_emo_khac_") + " ", s)
        return re.sub(r"(_emo_[a-z]+_)(?:\s+\1)+", r"\1", s)        # gộp token cảm xúc lặp liền nhau
    s = EMOJI_RE.sub(lambda m: " " + m.group(0) + " ", s)          # "token": tách mỗi emoji thành 1 từ
    return re.sub(rf"([{EMOJI}])(?:\s+\1)+", r"\1", s)


def bo_ky_tu_dac_biet(s, giu_emoji):
    giu = EMOJI if giu_emoji else ""
    return re.sub(rf"[^\w\s{giu}]", " ", s)


def _chu_goc(ch):
    return unicodedata.normalize("NFD", ch)[0]


def _cat_duoi_keo_dai(tok):
    while len(tok) >= 2 and tok[-1] in "aeiouy" and _chu_goc(tok[-2]) == tok[-1]:
        tok = tok[:-1]
    return tok


def rut_gon_lap(s):
    s = TIENG_CUOI.sub(" haha ", s)
    s = re.sub(r"haha(?:\s+haha)+", "haha", s)
    s = re.sub(r"([^\W\d_])\1{2,}", r"\1", s)
    return " ".join(_cat_duoi_keo_dai(t) for t in s.split())


def tra_tu_dien(tokens, bang):
    out = []
    for t in tokens:
        out.extend(bang.get(t, t).split())
    return out


def lam_sach(text, cfg=None):
    c = dict(CAU_HINH_DAY_DU, **(cfg or {}))
    s = "" if text is None or (isinstance(text, float)) else str(text)
    if not c["co_ban"]:
        return s
    if c["unicode"]:
        s = chuan_hoa_unicode(s)
    s = s.lower()
    if c["dau_thanh"]:
        s = thong_nhat_dau_thanh(s)
    if c["url_so"]:
        s = thay_url_mention(s)
    if c["tuc_tiu"]:
        s = xu_ly_ne_kiem_duyet(s)
    s = xu_ly_emoticon(s, c["emoji"])        # để "<3" không thành "< _so_"
    if c["url_so"] and not c["giu_so"]:
        s = thay_so(s)
    s = xu_ly_emoji(s, c["emoji"])
    s = bo_ky_tu_dac_biet(s, giu_emoji=(c["emoji"] == "token"))
    if c["lap_ky_tu"]:
        s = rut_gon_lap(s)
    tokens = s.split()
    if c["teencode"]:
        tokens = tra_tu_dien(tokens, TEENCODE)
    if c["tuc_tiu"]:
        tokens = tra_tu_dien(tokens, TUC_TIU[c["tuc_tiu"]])
    if c["chu_don"]:
        tokens = tra_tu_dien(tokens, CHU_DON)
    if c["stopword"]:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return " ".join(tokens)



# 4. LÀM SẠCH Ở MỨC TẬP DỮ LIỆU (dùng cho tập train)
def lam_sach_tap_train(df, cfg=None, khu_trung_lap=True, mau_thuan="da_so", cot_text="free_text", cot_nhan="label_id"):
    nk = {"ban đầu": len(df)}
    d = df[[cot_text, cot_nhan]].copy()
    d[cot_text] = d[cot_text].fillna("")
    d = d[(d[cot_text].str.strip() != "") & (d[cot_text].str.strip() != "#ERROR!")]
    nk["sau khi bỏ dòng rỗng / #ERROR!"] = len(d)

    d["text_clean"] = d[cot_text].map(lambda s: lam_sach(s, cfg))
    d = d[d["text_clean"].str.strip() != ""]
    nk["sau khi bỏ câu rỗng sau làm sạch"] = len(d)
    if not khu_trung_lap:
        return d.reset_index(drop=True), nk

    nhom = d.groupby("text_clean")[cot_nhan]
    so_nhan = nhom.transform("nunique")
    khong_mt = d[so_nhan == 1].drop_duplicates("text_clean")
    mt = d[so_nhan > 1]
    nk["số câu mâu thuẫn nhãn (sau làm sạch)"] = mt["text_clean"].nunique()
    if mau_thuan == "giu":
        mt = mt.drop_duplicates(["text_clean", cot_nhan])
    elif mau_thuan == "da_so":
        def chon(g):
            vc = g[cot_nhan].value_counts()
            if len(vc) > 1 and vc.iloc[0] == vc.iloc[1]:
                return None
            r = g.iloc[0].copy(); r[cot_nhan] = vc.index[0]; return r
        rows = [chon(g) for _, g in mt.groupby("text_clean")]
        mt = pd.DataFrame([r for r in rows if r is not None], columns=d.columns)
    else:
        mt = mt.iloc[0:0]
    out = pd.concat([khong_mt, mt]).sort_index().reset_index(drop=True)
    out[cot_nhan] = out[cot_nhan].astype(int)
    nk["sau khi khử trùng lặp + xử lý mâu thuẫn"] = len(out)
    return out, nk


def lam_sach_tap_danh_gia(df, cfg=None, cot_text="free_text"):
    d = df.copy()
    d[cot_text] = d[cot_text].fillna("")
    d["text_clean"] = d[cot_text].map(lambda s: lam_sach(s, cfg))
    return d


# PHẦN B BIỂU DIỄN ĐẶC TRƯNG
VN_DAU = set("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")

# Từ điển nhỏ dùng cho đặc trưng phụ (soạn từ khảo sát tập train ở mục 2 của notebook, không nhìn validation/test)
TU_TUC = {"địt", "lồn", "cặc", "đéo", "buồi", "đụ", "đĩ", "chịch", "fuck", "shit"}
TU_MIET_THI = {"mày", "thằng", "bọn", "lũ", "ngu", "óc", "súc", "chó", "câm", "sủa", "khốn", "láo"}

TEN_DAC_TRUNG_PHU = [
    "so_tu (log)", "so_ky_tu (log)", "ti_le_chu_hoa", "so_tu_viet_hoa (log)", "so_dau_cham_than (log)",
    "so_dau_hoi (log)", "co_lap_dau_cau", "co_keo_dai_ky_tu", "so_emoji (log)", "so_emoticon (log)",
    "ti_le_tu_khong_dau", "so_tu_tuc (log)", "so_tu_miet_thi (log)",
]


def _mot_cau(goc, sach):
    goc = unicodedata.normalize("NFC", goc if isinstance(goc, str) else "")
    sach = sach if isinstance(sach, str) else ""
    tu = goc.split()
    chu = [c for c in goc if c.isalpha()]
    tu_chu = [w for w in re.findall(r"[^\W\d_]+", goc) if len(w) >= 2]
    thap = goc.lower()
    tok = sach.split()
    return [
        np.log1p(len(tu)),
        np.log1p(len(goc)),
        sum(c.isupper() for c in chu) / len(chu) if chu else 0.0,
        np.log1p(sum(w.isupper() for w in tu_chu)),
        np.log1p(goc.count("!")),
        np.log1p(goc.count("?")),
        float(bool(re.search(r"([!?.])\1+", goc))),
        float(bool(re.search(r"([^\W\d_])\1{2,}", goc))),
        np.log1p(len(EMOJI_RE.findall(goc))),
        np.log1p(sum(len(p.findall(thap)) for p, _ in EMOTICON)),
        (sum(not any(c in VN_DAU for c in w.lower()) for w in tu_chu) / len(tu_chu)) if tu_chu else 0.0,
        np.log1p(sum(t in TU_TUC for t in tok)),
        np.log1p(sum(t in TU_MIET_THI for t in tok)),
    ]


def trich_dac_trung_phu(df):
    if isinstance(df, pd.DataFrame):
        goc, sach = df["free_text"].tolist(), df["text_clean"].tolist()
    else:
        goc, sach = list(df[:, 0]), list(df[:, 1])
    return np.array([_mot_cau(g, s) for g, s in zip(goc, sach)], dtype=float)


def tao_bo_dac_trung(dung_tu=True, dung_ky_tu=False, dung_phu=True,
                     ngram_tu=(1, 3), ngram_ky_tu=(2, 6), min_df=2, kieu="tfidf"):
    def vec(**kw):
        if kieu == "dem":
            return TfidfVectorizer(use_idf=False, norm=None, **kw)
        if kieu == "nhi_phan":
            return TfidfVectorizer(use_idf=False, norm=None, binary=True, **kw)
        return TfidfVectorizer(sublinear_tf=True, **kw)                     # TF-IDF, TF lấy log

    khoi = []
    if dung_tu:
        khoi.append(("tu", vec(tokenizer=str.split, token_pattern=None, lowercase=False,
                               ngram_range=ngram_tu, min_df=min_df), "text_clean"))
    if dung_ky_tu:
        khoi.append(("ky_tu", vec(analyzer="char_wb", lowercase=False, ngram_range=ngram_ky_tu,
                                  min_df=min_df), "text_clean"))
    if dung_phu:
        khoi.append(("phu", Pipeline([("trich", FunctionTransformer(trich_dac_trung_phu)),
                                      ("chuan_hoa", StandardScaler())]), ["free_text", "text_clean"]))
    return ColumnTransformer(khoi, sparse_threshold=1.0)


def ten_dac_trung(bo):
    ten = []
    for name, tf, _ in bo.transformers_:
        if name in ("tu", "ky_tu"):
            ten += [f"[{'từ' if name == 'tu' else 'ký tự'}] {t}" for t in tf.get_feature_names_out()]
        elif name == "phu":
            ten += [f"[phụ] {t}" for t in TEN_DAC_TRUNG_PHU]
    return np.array(ten)



# PHẦN C HÀM HỖ TRỢ HUẤN LUYỆN MLP
def oversampling(X, y, ti_le=0.5, seed=42):
    rng = np.random.default_rng(seed)
    n_max = np.bincount(y).max()
    chi_so = [np.arange(len(y))]
    for c in np.unique(y):
        thieu = int(ti_le * n_max) - (y == c).sum()
        if thieu > 0:
            chi_so.append(rng.choice(np.where(y == c)[0], thieu, replace=True))
    chi_so = np.concatenate(chi_so)
    rng.shuffle(chi_so)
    return X[chi_so], y[chi_so]


def huan_luyen_mlp(X_hoc, y_hoc, X_dung, y_dung, so_no_ron=128, dung_os=True, so_epoch=25, kien_nhan=4, seed=42):
    import copy
    from sklearn.metrics import f1_score, log_loss
    from sklearn.neural_network import MLPClassifier
    X, y = oversampling(X_hoc, y_hoc, seed=seed) if dung_os else (X_hoc, y_hoc)
    mlp = MLPClassifier(hidden_layer_sizes=(so_no_ron,), activation="relu", solver="adam", alpha=1e-4,
                        batch_size=256, learning_rate_init=1e-3, random_state=seed)
    lich_su, tot, diem_tot, ep_tot, cho = [], None, -1.0, 0, 0
    for ep in range(1, so_epoch + 1):
        mlp.partial_fit(X, y, classes=np.array([0, 1, 2]))
        xac_suat = mlp.predict_proba(X_dung)
        f1 = f1_score(y_dung, xac_suat.argmax(axis=1), average="macro")
        lich_su.append(dict(epoch=ep, loss_hoc=mlp.loss_, loss_dung_som=log_loss(y_dung, xac_suat, labels=[0, 1, 2]),
                            f1_dung_som=f1 * 100))
        print(f"  epoch {ep}: loss học = {mlp.loss_:.4f} | loss dừng sớm = {lich_su[-1]['loss_dung_som']:.4f} "
              f"| macro-F1 dừng sớm = {f1 * 100:.2f}")
        if f1 > diem_tot:
            diem_tot, ep_tot, tot, cho = f1, ep, copy.deepcopy(mlp), 0
        else:
            cho += 1
            if cho >= kien_nhan:
                break
    return tot, ep_tot, pd.DataFrame(lich_su)
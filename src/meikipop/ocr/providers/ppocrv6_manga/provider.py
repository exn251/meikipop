import logging
import os
import re
import threading
import unicodedata
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

from meikipop.ocr.interface import BoundingBox, OcrProvider, Paragraph, Word

logger = logging.getLogger(__name__)

cv2 = None
ort = None
pyclipper = None
Polygon = None
hf_hub_download = None


class PPOCRv6MangaProvider(OcrProvider):
    NAME = "PP-OCRv6 Manga (local)"

    HF_REPO_ID = 'Kellenok/PP-OCRv6_manga'
    HF_SPACE_ID = 'Kellenok/PP-OCR_manga'

    DROPLET_CHARS = {
        'し', 'つ', 'ひ', 'く', 'ノ', 'と', 'つっ', 'へ',
        'S', 's', '2', '1', 'c', 'C', 'I', 'l', 'ー', '〜', '・', '、', '…', '..'
    }
    REJECT_PATTERNS = {'..', '...', '……', 'o。'}
    _KANA = re.compile(r'[ぁ-ゖァ-ヺー]')
    _SMALL = set('ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ')
    _PUNCT = set('「」『』！？!?…。、―・~〜～()（）♡♥☆★※')

    def _import_dependencies(self):
        global cv2, ort, pyclipper, Polygon, hf_hub_download
        logger.info('Loading dependencies for PP-OCRv6 Manga')
        try:
            import cv2 as _cv2
            import onnxruntime as _ort
            import pyclipper as _pyclipper
            from shapely.geometry import Polygon as _Polygon
            cv2 = _cv2
            ort = _ort
            pyclipper = _pyclipper
            Polygon = _Polygon
        except ImportError as e:
            logger.warning(f'Missing dependency for PP-OCRv6 Manga: {e}')
            return False
        try:
            from huggingface_hub import hf_hub_download as _hf_hub_download
            hf_hub_download = _hf_hub_download
        except ImportError:
            hf_hub_download = None
        return True

    def __init__(self, config=None):
        config = config or {}
        self.available = False

        dependencies_available = self._import_dependencies()
        if not dependencies_available:
            logger.warning('Dependencies not available, PP-OCRv6 Manga will not work!')
            return

        self.thresh = config.get('thresh', 0.15)
        self.box_thresh = config.get('box_thresh', 0.25)
        self.unclip_ratio = config.get('unclip_ratio', 1.5)
        self.filter_furigana = config.get('filter_furigana', True)
        self.check_visual_barriers = config.get('check_visual_barriers', True)
        self.gpu = config.get('gpu', True)
        self.det_model = config.get('det_model', 'tiny')
        self.use_fp16_rec = config.get('use_fp16_rec', True)
        self.rec_batch_size = max(1, int(config.get('rec_batch_size', 8)))

        rec_version = config.get('rec_version', 'v0.3')
        self.rec_version = rec_version if rec_version in ('v0.1', 'v0.2', 'v0.3') else 'v0.3'

        self.model_dir = Path.home() / '.config' / 'ppocrv6_manga' / self.rec_version
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self._inference_lock = threading.Lock()
        self.furi_clf = None

        try:
            self._load_dictionary()
            self._load_furigana_classifier()

            if self.det_model == 'tiny':
                try:
                    self.det_path = self._resolve_or_download('det/manga_det_fp16.onnx')
                except Exception:
                    self.det_path = self._resolve_or_download('det/manga_det.onnx')
            else:
                self.det_path = self._resolve_or_download('det/medium/manga_det_medium_exp.onnx', revision='exp')

            if self.use_fp16_rec:
                try:
                    self.rec_path = self._resolve_or_download('rec/manga_rec_fp16.onnx')
                except Exception as e:
                    logger.warning(f'FP16 recognizer unavailable ({e}), falling back to FP32')
                    self.rec_path = self._resolve_or_download('rec/manga_rec.onnx')
            else:
                self.rec_path = self._resolve_or_download('rec/manga_rec.onnx')

            self._load_models()
        except Exception as e:
            logger.error(f'Error initializing PP-OCRv6 Manga: {e}', exc_info=True)
            self.available = False
            raise

        self.available = True
        logger.info('PP-OCRv6 Manga ready')

    def _download_url(self, url, target_path):
        target_path = Path(target_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(target_path.suffix + '.part')
        try:
            urllib.request.urlretrieve(url, str(tmp_path))
            os.replace(tmp_path, target_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def _resolve_or_download(self, subpath, revision=None):
        rev = revision or self.rec_version
        candidates = [
            self.model_dir / subpath,
            self.model_dir / os.path.basename(subpath),
        ]
        for candidate in candidates:
            if candidate.exists() and candidate.stat().st_size > 0:
                return str(candidate)

        if hf_hub_download is not None:
            logger.info(f'Downloading {subpath} (revision={rev}) from {self.HF_REPO_ID}')
            try:
                return hf_hub_download(
                    repo_id=self.HF_REPO_ID,
                    filename=subpath,
                    revision=rev,
                    local_dir=str(self.model_dir)
                )
            except Exception as e:
                logger.warning(f'Hugging Face Hub download failed for {subpath}: {e}, falling back to direct URL')

        target_file = self.model_dir / subpath
        url = f'https://huggingface.co/{self.HF_REPO_ID}/resolve/{rev}/{subpath}'
        logger.info(f'Downloading {subpath} directly to {target_file}')
        self._download_url(url, target_file)
        if target_file.exists() and target_file.stat().st_size > 0:
            return str(target_file)

        raise FileNotFoundError(f'Model file {subpath} could not be resolved from {self.HF_REPO_ID} (revision={rev})')

    def _load_dictionary(self):
        dict_path = self._resolve_or_download('ppocrv6_dict.txt')
        with open(dict_path, encoding='utf-8') as f:
            lines = [line.strip('\r\n') for line in f if line.strip('\r\n')]

        if self.rec_version == 'v0.3':
            self.dict_chars = ['blank'] + lines + [' ']
        else:
            self.dict_chars = ['blank'] + lines[:18708] + [' ']

    def _load_furigana_classifier(self):
        clf_filename = 'furigana_clf.npz'
        bundled_clf = Path(__file__).parent / clf_filename
        if bundled_clf.exists() and bundled_clf.stat().st_size > 0:
            clf_path = bundled_clf
            logger.info(f'Using bundled {clf_filename}')
        else:
            clf_path = self.model_dir / clf_filename

        if not (clf_path.exists() and clf_path.stat().st_size > 0):
            downloaded = False
            if hf_hub_download is not None:
                try:
                    logger.info(f'Fetching {clf_filename} from HF Space {self.HF_SPACE_ID}')
                    clf_path = Path(hf_hub_download(
                        repo_id=self.HF_SPACE_ID,
                        repo_type='space',
                        filename=clf_filename,
                        local_dir=str(self.model_dir)
                    ))
                    downloaded = True
                except Exception:
                    pass

            if not downloaded:
                urls = [
                    f'https://huggingface.co/spaces/{self.HF_SPACE_ID}/resolve/main/{clf_filename}',
                    f'https://huggingface.co/spaces/Kellenok/PP-OCRv6_manga/resolve/main/{clf_filename}',
                ]
                for url in urls:
                    try:
                        logger.info(f'Downloading {clf_filename} directly from {url}')
                        self._download_url(url, clf_path)
                        if clf_path.exists() and clf_path.stat().st_size > 0:
                            downloaded = True
                            break
                    except Exception:
                        continue

        if clf_path.exists() and clf_path.stat().st_size > 0:
            try:
                with np.load(str(clf_path)) as npz:
                    self.furi_clf = {k: npz[k] for k in npz.files}
                logger.info('Loaded furigana classifier for PP-OCRv6 Manga')
            except Exception as e:
                logger.warning(f'Could not parse furigana_clf.npz ({e}), using heuristic fallback')
                self.furi_clf = None
        else:
            logger.warning('furigana_clf.npz unavailable, using heuristic fallback')
            self.furi_clf = None

    def _load_models(self):
        logger.info('Loading PP-OCRv6 Manga ONNX models')
        available_providers = ort.get_available_providers()
        providers = []
        if self.gpu:
            for p in ('CUDAExecutionProvider', 'DmlExecutionProvider', 'CoreMLExecutionProvider'):
                if p in available_providers:
                    providers.append(p)
        providers.append('CPUExecutionProvider')

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess_opts.add_session_config_entry("session.inter_op.allow_spinning", "0")

        try:
            self.sess_det = ort.InferenceSession(self.det_path, sess_options=sess_opts, providers=providers)
        except Exception as e:
            logger.warning(f'PP-OCRv6 Manga detector fallback to CPU ({e})')
            self.sess_det = ort.InferenceSession(self.det_path, sess_options=sess_opts, providers=['CPUExecutionProvider'])
        self.det_is_fp16 = 'float16' in self.sess_det.get_inputs()[0].type

        try:
            self.sess_rec = ort.InferenceSession(self.rec_path, sess_options=sess_opts, providers=providers)
        except Exception as e:
            logger.warning(f'PP-OCRv6 Manga recognizer fallback to CPU ({e})')
            cpu_opts = ort.SessionOptions()
            cpu_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            cpu_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            cpu_opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            self.sess_rec = ort.InferenceSession(self.rec_path, sess_options=cpu_opts, providers=['CPUExecutionProvider'])
        self.rec_is_fp16 = 'float16' in self.sess_rec.get_inputs()[0].type

        rec_shape = self.sess_rec.get_inputs()[0].shape
        self.rec_supports_batch = len(rec_shape) > 0 and rec_shape[0] != 1
        effective_batch = self.rec_batch_size if self.rec_supports_batch else 1

        logger.info(f'PP-OCRv6 Manga det provider: {self.sess_det.get_providers()[0]} (fp16={self.det_is_fp16})')
        logger.info(f'PP-OCRv6 Manga rec provider: {self.sess_rec.get_providers()[0]} (fp16={self.rec_is_fp16}, batch={effective_batch})')

    def _run_det(self, inp_tensor):
        inp_name = self.sess_det.get_inputs()[0].name
        inp_dtype = np.float16 if self.det_is_fp16 else np.float32
        with self._inference_lock:
            out = self.sess_det.run(None, {inp_name: inp_tensor.astype(inp_dtype)})[0]
        return out[0, 0].astype(np.float32)

    def _run_rec_batch(self, tensors):
        if not tensors:
            return []

        rec_inp_name = self.sess_rec.get_inputs()[0].name
        rec_dtype = np.float16 if self.rec_is_fp16 else np.float32

        if not self.rec_supports_batch or self.rec_batch_size <= 1 or len(tensors) == 1:
            results = []
            with self._inference_lock:
                for t in tensors:
                    out = self.sess_rec.run(None, {rec_inp_name: t[np.newaxis, ...].astype(rec_dtype)})[0]
                    results.append(self._decode_ctc(out[0].astype(np.float32)))
            return results

        # Sort by width to minimize right-side padding within each batch
        order = sorted(range(len(tensors)), key=lambda i: tensors[i].shape[2])
        texts = [''] * len(tensors)

        for start in range(0, len(order), self.rec_batch_size):
            batch_indices = order[start:start + self.rec_batch_size]
            widths = [tensors[i].shape[2] for i in batch_indices]
            max_w = max(widths)
            batch_arr = np.empty((len(batch_indices), 3, 48, max_w), dtype=np.float32)

            for bi, orig_i in enumerate(batch_indices):
                t = tensors[orig_i]
                w = t.shape[2]
                batch_arr[bi, :, :, :w] = t
                if w < max_w:
                    pad_val = float(np.median(t[:, :, max(0, w - 2):w]))
                    batch_arr[bi, :, :, w:] = pad_val

            with self._inference_lock:
                batch_logits = self.sess_rec.run(None, {rec_inp_name: batch_arr.astype(rec_dtype)})[0].astype(np.float32)

            for bi, orig_i in enumerate(batch_indices):
                logits = batch_logits[bi]
                w = widths[bi]
                if w < max_w:
                    t_len = logits.shape[0]
                    valid_t = max(1, min(t_len, int(np.ceil(t_len * (w / float(max_w))))))
                    logits = logits[:valid_t]
                texts[orig_i] = self._decode_ctc(logits)

        return texts

    @staticmethod
    def _unclip_box(box_pts, unclip_ratio=1.5):
        poly = Polygon(box_pts)
        if poly.area <= 0 or poly.length <= 0:
            return None
        distance = poly.area * unclip_ratio / poly.length
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(box_pts.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        expanded = offset.Execute(distance)
        if not expanded:
            return None
        paths = sorted(expanded, key=lambda p: Polygon(np.array(p)).area if len(p) >= 3 else 0.0, reverse=True)
        return np.array(paths[0], dtype=np.float32)

    @staticmethod
    def _box_score_fast(pred, box):
        h, w = pred.shape[:2]
        b = box.copy().astype(np.int32)
        xmin = np.clip(np.floor(b[:, 0].min()).astype(np.int32), 0, w - 1)
        xmax = np.clip(np.ceil(b[:, 0].max()).astype(np.int32), 0, w - 1)
        ymin = np.clip(np.floor(b[:, 1].min()).astype(np.int32), 0, h - 1)
        ymax = np.clip(np.ceil(b[:, 1].max()).astype(np.int32), 0, h - 1)
        if xmax < xmin or ymax < ymin:
            return 0.0
        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        bb = b.copy()
        bb[:, 0] -= xmin
        bb[:, 1] -= ymin
        cv2.fillPoly(mask, [bb.reshape(-1, 2)], 1)
        return float(cv2.mean(pred[ymin:ymax + 1, xmin:xmax + 1], mask)[0])

    @staticmethod
    def _contains_kanji(text):
        return any(('\u4e00' <= ch <= '\u9fff') or ('\u3400' <= ch <= '\u4dbf') or ch in '々〆ヶ' for ch in text)

    @staticmethod
    def _cells(t):
        t = ''.join((t or '').split())
        return re.sub(r'\.{3}', '…', re.sub(r'[!?！？]{2,}', '!', t))

    @staticmethod
    def _line_vertical(mb, page_is_v):
        w, h = mb['xmax'] - mb['xmin'], mb['ymax'] - mb['ymin']
        return True if h > 1.2 * w else False if w > 1.2 * h else page_is_v

    @classmethod
    def _kanji_under(cls, ts_box, mb, tm, mv):
        m0, m1 = (mb['ymin'], mb['ymax']) if mv else (mb['xmin'], mb['xmax'])
        s0, s1 = (ts_box['ymin'], ts_box['ymax']) if mv else (ts_box['xmin'], ts_box['xmax'])
        p = (m1 - m0) / max(1, len(tm))
        return sum(cls._contains_kanji(c) for k, c in enumerate(tm) if s0 - p <= m0 + (k + 0.5) * p <= s1 + p)

    @classmethod
    def _furigana_features(cls, sub, main, is_v):
        b, mb = sub['box'], main['box']
        mv = cls._line_vertical(mb, is_v)
        sw, sh = b['xmax'] - b['xmin'], b['ymax'] - b['ymin']
        mw, mh = mb['xmax'] - mb['xmin'], mb['ymax'] - mb['ymin']
        s_len, s_th, m_len, m_th = (sh, sw, mh, mw) if mv else (sw, sh, mw, mh)
        if mv:
            ov = max(0.0, min(b['ymax'], mb['ymax']) - max(b['ymin'], mb['ymin']))
            side = (b['cx'] - mb['cx']) / max(1e-3, m_th)
            gap = (b['xmin'] - mb['xmax']) if side > 0 else (mb['xmin'] - b['xmax'])
        else:
            ov = max(0.0, min(b['xmax'], mb['xmax']) - max(b['xmin'], mb['xmin']))
            side = (mb['cy'] - b['cy']) / max(1e-3, m_th)
            gap = (mb['ymin'] - b['ymax']) if side > 0 else (b['ymin'] - mb['ymax'])
        gap /= max(1e-3, m_th)
        if ov <= 0 or gap > 2.0 or gap < -1.0:
            return None
        ts = cls._cells(unicodedata.normalize('NFKC', sub['text'] or ''))
        tm = cls._cells(unicodedata.normalize('NFKC', main['text'] or ''))
        if not ts or not tm:
            return None
        ku = cls._kanji_under(b, mb, tm, mv)
        ks = sum(cls._contains_kanji(c) for c in ts)
        km = sum(cls._contains_kanji(c) for c in tm)
        return [
            side,
            ov / max(1e-3, m_len),
            ov / max(1e-3, s_len),
            gap,
            s_th / max(1e-3, m_th),
            s_len / max(1e-3, m_len),
            (s_len / max(1, len(ts))) / max(1e-3, m_len / max(1, len(tm))),
            float(len(ts)),
            float(len(tm)),
            len(cls._KANA.findall(ts)) / max(1, len(ts)),
            float(ks),
            km / max(1, len(tm)),
            float(ku),
            len(ts) / max(1, ku),
            float(sum(c in cls._PUNCT for c in ts)),
            float(sum(c in cls._PUNCT for c in tm)),
            float(sum(c in cls._SMALL for c in ts)),
            sum(c.isascii() for c in ts) / max(1, len(ts)),
            float((sh > sw) == mv),
            float(mv),
            m_th / max(1e-3, m_len),
        ]

    def _furigana_proba(self, X):
        F = self.furi_clf
        s = np.full(len(X), float(np.asarray(F['baseline']).item()))
        rows = np.arange(len(X))
        for st in F['start']:
            i = np.full(len(X), st)
            while True:
                live = F['is_leaf'][i] == 0
                if not live.any():
                    break
                v = X[rows[live], F['feature'][i[live]]]
                left = np.where(np.isnan(v), F['missing_left'][i[live]] == 1, v <= F['threshold'][i[live]])
                i[live] = st + np.where(left, F['left'][i[live]], F['right'][i[live]])
            s += F['value'][i]
        return 1.0 / (1.0 + np.exp(-s))

    @classmethod
    def _is_furigana_pair_heuristic(cls, sub_line, main_line, is_vertical=True):
        text_sub = sub_line['text'].strip()
        text_main = main_line['text'].strip()
        if not text_sub or not text_main or cls._contains_kanji(text_sub) or not cls._contains_kanji(text_main):
            return False
        if any(p in text_sub for p in cls._PUNCT) or len(text_sub) > 8:
            return False

        b_sub, b_main = sub_line['box'], main_line['box']
        sub_w, sub_h = b_sub['xmax'] - b_sub['xmin'], b_sub['ymax'] - b_sub['ymin']
        main_w, main_h = b_main['xmax'] - b_main['xmin'], b_main['ymax'] - b_main['ymin']

        sub_th, main_th = min(sub_w, sub_h), min(main_w, main_h)
        if sub_th > 32.0 or sub_th > main_th * 0.75:
            return False
        if max(sub_w, sub_h) > max(main_w, main_h) * 1.05:
            return False

        proximity_limit = min(16.0, max(8.0, main_th * 0.35))
        if is_vertical:
            if b_sub['cx'] <= b_main['cx']:
                return False
            oy = max(0.0, min(b_sub['ymax'], b_main['ymax']) - max(b_sub['ymin'], b_main['ymin']))
            return (oy / max(0.001, min(sub_h, main_h)) >= 0.05) and (max(0.0, b_sub['xmin'] - b_main['xmax']) <= proximity_limit)
        else:
            if b_sub['cy'] >= b_main['cy']:
                return False
            ox = max(0.0, min(b_sub['xmax'], b_main['xmax']) - max(b_sub['xmin'], b_main['xmin']))
            return (ox / max(0.001, min(sub_w, main_w)) >= 0.05) and (max(0.0, b_main['ymin'] - b_sub['ymax']) <= proximity_limit)

    def _mark_furigana(self, lines, is_vertical):
        if not lines or len(lines) < 2:
            return

        if self.furi_clf is not None:
            feats, idx = [], []
            for i, s in enumerate(lines):
                for j, m in enumerate(lines):
                    if i != j:
                        f = self._furigana_features(s, m, is_vertical)
                        if f is not None:
                            feats.append(f)
                            idx.append(i)
            if feats:
                probs = self._furigana_proba(np.array(feats, np.float32))
                thr = float(np.asarray(self.furi_clf['thr']).item()) if 'thr' in self.furi_clf else 0.5
                for i, q in zip(idx, probs):
                    if q >= thr:
                        lines[i]['is_furigana'] = True
        else:
            for i, l1 in enumerate(lines):
                for j, l2 in enumerate(lines):
                    if i != j and self._is_furigana_pair_heuristic(l1, l2, is_vertical=is_vertical):
                        l1['is_furigana'] = True
                        break

    @staticmethod
    def _has_visual_barrier(gray_img, box_a, box_b, is_vertical):
        if gray_img is None:
            return False

        H, W = gray_img.shape[:2]
        ax1, ay1, ax2, ay2 = box_a['xmin'], box_a['ymin'], box_a['xmax'], box_a['ymax']
        bx1, by1, bx2, by2 = box_b['xmin'], box_b['ymin'], box_b['xmax'], box_b['ymax']

        if is_vertical:
            if ax1 > bx1:
                ax1, ay1, ax2, ay2, bx1, by1, bx2, by2 = bx1, by1, bx2, by2, ax1, ay1, ax2, ay2
            gx1, gx2 = int(round(ax2)), int(round(bx1))
            oy1, oy2 = max(0, int(round(max(ay1, by1)))), min(H, int(round(min(ay2, by2))))
            if gx2 - gx1 < 3 or oy2 - oy1 < 8:
                return False
            if gx2 - gx1 >= 5:
                gx1 += 1
                gx2 -= 1

            crop_a = gray_img[max(0, int(ay1)):min(H, int(ay2)), max(0, int(ax1)):min(W, int(ax2))]
            crop_b = gray_img[max(0, int(by1)):min(H, int(by2)), max(0, int(bx1)):min(W, int(bx2))]
            if crop_a.size > 0 and crop_b.size > 0:
                if (crop_a < 80).mean() > 0.55 and (crop_b < 80).mean() > 0.55:
                    return False

            strip = gray_img[oy1:oy2, max(0, gx1):min(W, gx2)]
            dark = (strip < 115).astype(np.uint8)
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
            ov_len = oy2 - oy1
            min_seg = max(15, int(0.30 * ov_len))
            row_mask = np.zeros(ov_len, dtype=bool)
            for lbl in range(1, num_labels):
                sh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                if sh >= min_seg:
                    sy = int(stats[lbl, cv2.CC_STAT_TOP])
                    row_mask[sy:sy + sh] = True
            return float(row_mask.mean()) >= 0.80
        else:
            if ay1 > by1:
                ax1, ay1, ax2, ay2, bx1, by1, bx2, by2 = bx1, by1, bx2, by2, ax1, ay1, ax2, ay2
            gy1, gy2 = int(round(ay2)), int(round(by1))
            ox1, ox2 = max(0, int(round(max(ax1, bx1)))), min(W, int(round(min(ax2, bx2))))
            if gy2 - gy1 < 3 or ox2 - ox1 < 8:
                return False
            if gy2 - gy1 >= 5:
                gy1 += 1
                gy2 -= 1

            crop_a = gray_img[max(0, int(ay1)):min(H, int(ay2)), max(0, int(ax1)):min(W, int(ax2))]
            crop_b = gray_img[max(0, int(by1)):min(H, int(by2)), max(0, int(bx1)):min(W, int(bx2))]
            if crop_a.size > 0 and crop_b.size > 0:
                if (crop_a < 80).mean() > 0.55 and (crop_b < 80).mean() > 0.55:
                    return False

            strip = gray_img[max(0, gy1):min(H, gy2), ox1:ox2]
            dark = (strip < 115).astype(np.uint8)
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
            ov_len = ox2 - ox1
            min_seg = max(15, int(0.30 * ov_len))
            col_mask = np.zeros(ov_len, dtype=bool)
            for lbl in range(1, num_labels):
                sw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                if sw >= min_seg:
                    sx = int(stats[lbl, cv2.CC_STAT_LEFT])
                    col_mask[sx:sx + sw] = True
            return float(col_mask.mean()) >= 0.80

    @staticmethod
    def _order_quad_tl_tr_br_bl(points):
        pts = np.array(points, dtype=np.float32)
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    @classmethod
    def _get_rotate_crop_image(cls, img, points):
        rect = cls._order_quad_tl_tr_br_bl(points)
        (tl, tr, br, bl) = rect

        width_a = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        width_b = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        max_width = max(int(width_a), int(width_b))
        height_a = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        height_b = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        max_height = max(int(height_a), int(height_b))

        if max_width <= 0 or max_height <= 0:
            return np.zeros((10, 10, 3), dtype=np.uint8), rect

        dst = np.array([[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(img, M, (max_width, max_height), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_LINEAR)

        new_points = rect
        if max_height > max_width and (max_width / float(max_height)) >= 0.25 and max_width >= 24:
            gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
            _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            proj = np.sum(bin_img, axis=0)
            x1, x2 = 0, max_width

            # Right trim (furigana)
            r_start, r_end = int(max_width * 0.55), int(max_width * 0.90)
            zero_cols = [x for x in range(r_start, r_end) if proj[x] == 0]
            if zero_cols:
                split_r = zero_cols[0]
                right_mask = bin_img[:, split_r:]
                right_rows = np.where(np.sum(right_mask, axis=1) > 0)[0]
                if len(right_rows) >= 8:
                    left_mask = bin_img[:, :split_r]
                    left_rows = np.sum(left_mask, axis=1) > 0
                    overlap = np.sum(left_rows[right_rows])
                    alongside_ratio = overlap / float(len(right_rows))
                    right_area = np.sum(right_mask > 0)
                    left_area = np.sum(left_mask > 0)
                    if alongside_ratio >= 0.85 and 15 <= right_area <= 0.35 * left_area and right_rows[0] < int(max_height * 0.75):
                        x2 = split_r

            # Left trim (stray bubble border noise)
            l_start = max(3, int(max_width * 0.10))
            l_end = int(max_width * 0.25)
            l_zeros = [x for x in range(l_start, l_end) if proj[x] == 0]
            if l_zeros:
                split_l = l_zeros[-1] + 1
                left_mask = bin_img[:, :split_l]
                left_rows = np.where(np.sum(left_mask, axis=1) > 0)[0]
                if len(left_rows) >= 8:
                    mid_mask = bin_img[:, split_l:x2]
                    mid_rows = np.sum(mid_mask, axis=1) > 0
                    overlap = np.sum(mid_rows[left_rows])
                    alongside_ratio = overlap / float(len(left_rows))
                    left_area = np.sum(left_mask > 0)
                    mid_area = np.sum(mid_mask > 0)
                    if alongside_ratio >= 0.85 and 15 <= left_area <= 0.35 * mid_area and left_rows[0] < int(max_height * 0.75):
                        x1 = split_l

            if (x2 - x1) >= 16 and (x1 > 0 or x2 < max_width):
                warped = warped[:, x1:x2]
                _, M_inv = cv2.invert(M)
                trimmed_corners = np.array([[[x1, 0], [x2 - 1, 0], [x2 - 1, max_height - 1], [x1, max_height - 1]]], dtype=np.float32)
                new_points = cv2.perspectiveTransform(trimmed_corners, M_inv)[0]

        if warped.shape[0] > warped.shape[1]:
            warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return warped, new_points

    @staticmethod
    def _prepare_rec_crop(crop):
        if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
            return None
        if crop.shape[0] > crop.shape[1]:
            crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        natural_w = int(round(48.0 * crop.shape[1] / max(1, crop.shape[0])))
        target_w = max(16, min(2048, natural_w))
        c_inp = cv2.resize(crop, (target_w, 48)).astype(np.float32) / 255.0
        return ((c_inp - 0.5) / 0.5).transpose((2, 0, 1))

    def _decode_ctc(self, logits):
        indices = np.argmax(logits, axis=-1)
        chars = []
        for i, idx in enumerate(indices):
            if idx != 0 and (i == 0 or idx != indices[i - 1]):
                if idx < len(self.dict_chars):
                    chars.append(self.dict_chars[idx])
        return ''.join(chars).strip()

    @staticmethod
    def _vert(b):
        return (b['ymax'] - b['ymin']) > (b['xmax'] - b['xmin'])

    @classmethod
    def _thick(cls, b):
        return (b['xmax'] - b['xmin']) if cls._vert(b) else (b['ymax'] - b['ymin'])

    @classmethod
    def _touch(cls, a, b, grow):
        ta, tb = cls._thick(a), cls._thick(b)
        g = grow * min(ta, tb)
        return not (
            a['xmax'] + g < b['xmin'] or b['xmax'] + g < a['xmin'] or
            a['ymax'] + g < b['ymin'] or b['ymax'] + g < a['ymin']
        )

    @staticmethod
    def _same_column(b, c):
        if 'thick' in b and 'thick' in c['ls'][0]:
            cx = sum(x['cx'] for x in c['ls']) / len(c['ls'])
            return abs(b['cx'] - cx) < 0.5 * max(b['thick'], max(x['thick'] for x in c['ls']))
        return min(b['xmax'], c['xmax']) - max(b['xmin'], c['xmin']) > 0.5 * min(b['xmax'] - b['xmin'], c['xmax'] - c['xmin'])

    @classmethod
    def _order_lines(cls, ls, vert):
        if vert:
            cols = []
            for b in sorted(ls, key=lambda b: -b['cx']):
                for c in cols:
                    if cls._same_column(b, c):
                        c['ls'].append(b)
                        c['xmin'] = min(c['xmin'], b['xmin'])
                        c['xmax'] = max(c['xmax'], b['xmax'])
                        break
                else:
                    cols.append({'ls': [b], 'xmin': b['xmin'], 'xmax': b['xmax']})
            cols.sort(key=lambda c: -sum(x['cx'] for x in c['ls']) / len(c['ls']))
            return [b for c in cols for b in sorted(c['ls'], key=lambda b: b['ymin'])]

        rows = []
        for b in sorted(ls, key=lambda b: b['cy']):
            for r in rows:
                if min(b['ymax'], r['ymax']) - max(b['ymin'], r['ymin']) > 0.5 * min(b['ymax'] - b['ymin'], r['ymax'] - r['ymin']):
                    r['ls'].append(b)
                    r['ymin'] = min(r['ymin'], b['ymin'])
                    r['ymax'] = max(r['ymax'], b['ymax'])
                    break
            else:
                rows.append({'ls': [b], 'ymin': b['ymin'], 'ymax': b['ymax']})
        rows.sort(key=lambda r: r['ymin'] + r['ymax'])
        return [b for r in rows for b in sorted(r['ls'], key=lambda b: b['xmin'])]

    @classmethod
    def _group_and_order_blocks(cls, boxes, is_vertical=True, gray_img=None, grow=0.6):
        if not boxes:
            return []
        n = len(boxes)
        par = list(range(n))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i

        for i in range(n):
            for j in range(i + 1, n):
                vi = cls._vert(boxes[i])
                if vi == cls._vert(boxes[j]) and cls._touch(boxes[i], boxes[j], grow):
                    if gray_img is not None and cls._has_visual_barrier(gray_img, boxes[i], boxes[j], vi):
                        continue
                    par[find(i)] = find(j)

        blocks_dict = {}
        for i in range(n):
            blocks_dict.setdefault(find(i), []).append(boxes[i])

        blocks = []
        for ls in blocks_dict.values():
            if len(ls) > 1:
                v = sum(cls._vert(b) for b in ls) * 2 >= len(ls)
            else:
                v = cls._vert(ls[0]) if abs((ls[0]['ymax'] - ls[0]['ymin']) - (ls[0]['xmax'] - ls[0]['xmin'])) > 4 else is_vertical

            blocks.append({
                'ls': cls._order_lines(ls, v),
                'is_vertical': v,
                'xmin': min(b['xmin'] for b in ls),
                'xmax': max(b['xmax'] for b in ls),
                'ymin': min(b['ymin'] for b in ls),
                'ymax': max(b['ymax'] for b in ls),
            })

        blocks.sort(key=lambda b: b['ymin'])
        bands = []
        for b in blocks:
            for bd in bands:
                if min(b['ymax'], bd['ymax']) - max(b['ymin'], bd['ymin']) > 0.3 * min(b['ymax'] - b['ymin'], bd['ymax'] - bd['ymin']):
                    bd['bs'].append(b)
                    bd['ymin'] = min(bd['ymin'], b['ymin'])
                    bd['ymax'] = max(bd['ymax'], b['ymax'])
                    break
            else:
                bands.append({'bs': [b], 'ymin': b['ymin'], 'ymax': b['ymax']})

        ordered_blocks = []
        for bd in sorted(bands, key=lambda d: d['ymin']):
            ordered_blocks.extend(
                sorted(bd['bs'], key=lambda b: -(b['xmin'] + b['xmax']) if is_vertical else (b['xmin'] + b['xmax']))
            )
        return ordered_blocks

    def _detect_boxes_dbnet(self, img_bgr):
        H, W = img_bgr.shape[:2]

        margin = 16
        pad_img = cv2.copyMakeBorder(img_bgr, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=[255, 255, 255])
        pH, pW = pad_img.shape[:2]

        target_max = max(pH, pW)
        if target_max / min(pH, pW) > 2.0:
            scale = min(1.0, (0.75 * 960.0 * 960.0 / (pH * pW)) ** 0.5)
        else:
            scale = 960.0 / target_max if target_max > 960 else (max(1.0, 480.0 / target_max) if target_max < 480 else 1.0)

        th = max(int(round(pH * scale / 32) * 32), 64)
        tw = max(int(round(pW * scale / 32) * 32), 64)

        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        inp = cv2.resize(pad_img, (tw, th), interpolation=interp).astype(np.float32) / 255.0
        inp = (inp - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        inp_tensor = inp.transpose((2, 0, 1))[np.newaxis, ...]

        pred_map = self._run_det(inp_tensor)

        bitmap = pred_map > self.thresh
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
        bitmap_closed = cv2.morphologyEx((bitmap * 255).astype(np.uint8), cv2.MORPH_CLOSE, vert_kernel)

        contours, _ = cv2.findContours(bitmap_closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        raw_boxes = []

        for cnt in contours:
            pts = cnt.squeeze(1)
            if pts.ndim != 2 or pts.shape[0] < 4:
                continue

            score = self._box_score_fast(pred_map, pts)
            if score < self.box_thresh:
                continue

            unclipped = self._unclip_box(pts, self.unclip_ratio)
            if unclipped is None or len(unclipped) == 0:
                continue

            unclipped[:, 0] = unclipped[:, 0] * (pW / float(tw)) - margin
            unclipped[:, 1] = unclipped[:, 1] * (pH / float(th)) - margin

            (rcx, rcy), (rw, rh), angle = cv2.minAreaRect(unclipped.astype(np.float32))
            aspect = max(rw, rh) / max(1.0, min(rw, rh))
            angle_mod90 = abs(angle) % 90
            is_near_axis = (angle_mod90 <= 8.0) or (angle_mod90 >= 82.0)
            is_square_or_short = (aspect < 1.35) or (min(rw, rh) < 40)

            if is_near_axis or is_square_or_short:
                uxmin = max(0.0, float(np.min(unclipped[:, 0])))
                uxmax = min(float(W), float(np.max(unclipped[:, 0])))
                uymin = max(0.0, float(np.min(unclipped[:, 1])))
                uymax = min(float(H), float(np.max(unclipped[:, 1])))
                box_4pts = np.array([
                    [uxmin, uymin],
                    [uxmax, uymin],
                    [uxmax, uymax],
                    [uxmin, uymax],
                ], dtype=np.float32)
                is_rotated = False
            else:
                padded_rect = ((rcx, rcy), (rw + 4.0, rh + 4.0), angle)
                box_4pts = cv2.boxPoints(padded_rect)
                box_4pts[:, 0] = np.clip(box_4pts[:, 0], 0, W)
                box_4pts[:, 1] = np.clip(box_4pts[:, 1], 0, H)
                is_rotated = True

            xmin = max(0.0, float(np.min(box_4pts[:, 0])))
            xmax = min(float(W), float(np.max(box_4pts[:, 0])))
            ymin = max(0.0, float(np.min(box_4pts[:, 1])))
            ymax = min(float(H), float(np.max(box_4pts[:, 1])))

            if (xmax - xmin) < 6 or (ymax - ymin) < 6:
                continue

            raw_boxes.append({
                'xmin': xmin, 'xmax': xmax, 'ymin': ymin, 'ymax': ymax,
                'cx': (xmin + xmax) / 2.0, 'cy': (ymin + ymax) / 2.0,
                'score': float(score),
                'pts': box_4pts.tolist(),
                'is_rotated': is_rotated,
            })

        return raw_boxes

    @staticmethod
    def _to_normalized_bbox(xmin: float, ymin: float, xmax: float, ymax: float, img_width: int, img_height: int) -> BoundingBox:
        x1 = xmin / img_width
        y1 = ymin / img_height
        x2 = xmax / img_width
        y2 = ymax / img_height
        norm_w = x2 - x1
        norm_h = y2 - y1
        center_x = x1 + norm_w / 2.0
        center_y = y1 + norm_h / 2.0
        return BoundingBox(center_x, center_y, norm_w, norm_h)

    def scan(self, image: Image.Image) -> Optional[List[Paragraph]]:
        if not self.available:
            logger.error(f'{self.NAME} was not initialized correctly. Cannot perform scan.')
            return None

        try:
            img_rgb = np.array(image.convert("RGB"))
            img_height, img_width = img_rgb.shape[:2]
            if img_width == 0 or img_height == 0:
                logger.error('invalid image dimensions received.')
                return None

            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

            raw_boxes = self._detect_boxes_dbnet(img_bgr)
            if not raw_boxes:
                return []

            vert_weight, horiz_weight = 0.0, 0.0
            for b in raw_boxes:
                bw = b['xmax'] - b['xmin']
                bh = b['ymax'] - b['ymin']
                area = bw * bh
                if bh > bw * 1.1:
                    vert_weight += area
                elif bw > bh * 1.1:
                    horiz_weight += area
                else:
                    if img_height >= img_width:
                        vert_weight += area * 0.5
                    else:
                        horiz_weight += area * 0.5
            is_vertical = vert_weight >= horiz_weight

            crops = {}
            for b in raw_boxes:
                crop_img, new_pts = self._get_rotate_crop_image(img_bgr, b['pts'])
                crops[id(b)] = (crop_img, new_pts)
                b['thick'] = float(min(crop_img.shape[:2]))

            gray_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if self.check_visual_barriers else None
            ordered_blocks = self._group_and_order_blocks(raw_boxes, is_vertical=is_vertical, gray_img=gray_img)

            rec_items = []
            rec_tensors = []
            for block_idx, block in enumerate(ordered_blocks):
                for b in block['ls']:
                    crop, new_pts = crops[id(b)]
                    c_tensor = self._prepare_rec_crop(crop)
                    if c_tensor is None:
                        continue
                    rec_items.append((block_idx, b, new_pts))
                    rec_tensors.append(c_tensor)

            batch_texts = self._run_rec_batch(rec_tensors)

            temp_lines = []
            for (block_idx, b, new_pts), raw_text in zip(rec_items, batch_texts):
                text = re.sub(r'\s+', '', raw_text)
                if not text or text in self.REJECT_PATTERNS:
                    continue

                new_pts_arr = np.array(new_pts, dtype=np.float32)
                xmin = max(0.0, float(np.min(new_pts_arr[:, 0])))
                xmax = min(float(img_width), float(np.max(new_pts_arr[:, 0])))
                ymin = max(0.0, float(np.min(new_pts_arr[:, 1])))
                ymax = min(float(img_height), float(np.max(new_pts_arr[:, 1])))
                bw = xmax - xmin
                bh = ymax - ymin
                if bw <= 0 or bh <= 0:
                    continue

                if len(text) == 1 and not self._contains_kanji(text):
                    if (bw * bh) < 300 or max(bw, bh) < 24 or text in self.DROPLET_CHARS or text.isascii():
                        continue

                aspect = max(bw, bh) / max(1.0, min(bw, bh))
                line_vert = (bh >= bw) if aspect >= 1.25 else is_vertical

                b_updated = dict(b)
                b_updated['xmin'] = xmin
                b_updated['xmax'] = xmax
                b_updated['ymin'] = ymin
                b_updated['ymax'] = ymax
                b_updated['cx'] = (xmin + xmax) / 2.0
                b_updated['cy'] = (ymin + ymax) / 2.0

                temp_lines.append({
                    'block_idx': block_idx,
                    'box': b_updated,
                    'pts': new_pts_arr,
                    'is_rotated': b['is_rotated'],
                    'text': text,
                    'writing_direction': 'TOP_TO_BOTTOM' if line_vert else 'LEFT_TO_RIGHT',
                    'is_furigana': False,
                })

            if temp_lines:
                self._mark_furigana(temp_lines, is_vertical=is_vertical)

            lines_by_block = {}
            for item in temp_lines:
                if self.filter_furigana and item['is_furigana']:
                    continue
                lines_by_block.setdefault(item['block_idx'], []).append(item)

            paragraphs: List[Paragraph] = []
            for block_idx in sorted(lines_by_block.keys()):
                block_items = lines_by_block[block_idx]
                words_in_para: List[Word] = []
                line_texts: List[str] = []

                min_x = float('inf')
                min_y = float('inf')
                max_x = float('-inf')
                max_y = float('-inf')

                for item in block_items:
                    b = item['box']
                    line_text = item['text']
                    line_bbox = self._to_normalized_bbox(b['xmin'], b['ymin'], b['xmax'], b['ymax'], img_width, img_height)
                    words_in_para.append(Word(text=line_text, separator="", box=line_bbox))
                    line_texts.append(line_text)

                    min_x = min(min_x, b['xmin'])
                    min_y = min(min_y, b['ymin'])
                    max_x = max(max_x, b['xmax'])
                    max_y = max(max_y, b['ymax'])

                para_bbox = self._to_normalized_bbox(min_x, min_y, max_x, max_y, img_width, img_height)
                block_is_vertical = ordered_blocks[block_idx]['is_vertical']
                paragraphs.append(Paragraph(
                    full_text="".join(line_texts),
                    words=words_in_para,
                    box=para_bbox,
                    is_vertical=block_is_vertical
                ))

            return paragraphs

        except Exception as e:
            logger.error(f'an error occurred in {self.NAME}: {e}', exc_info=True)
            return None

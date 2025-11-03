# ocr.py
from paddleocr import PaddleOCR
import re
from config import OCR_USE_GPU, OCR_LANGS

class PlateOCR:
    def __init__(self, use_gpu=OCR_USE_GPU, langs=OCR_LANGS):
#        self.ocr = PaddleOCR(use_angle_cls=True, use_gpu=use_gpu, lang=langs)
        self.ocr = PaddleOCR(use_angle_cls=True, lang=langs)

    def read_plate(self, img):
        """
        img: BGR or RGB ndarray (OpenCV). PaddleOCR expects HxW or PIL but OpenCV ndarray is accepted.
        Returns: cleaned text or "" if none.
        """
        try:
            results = self.ocr.ocr(img, cls=True)
        except Exception as e:
            print("PaddleOCR exception:", e)
            return ""

        if not results:
            return ""

        # results is a list of lists; each item contains [(box), (text, confidence)]
        # collect texts by highest confidence
        texts = []
        for line in results:
            # depending on paddle version structure may differ slightly
            if len(line) >= 2:
                text_info = line[1]
            else:
                text_info = line
            if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                text, conf = text_info[0], text_info[1]
                texts.append((text, float(conf)))
            else:
                # fallback
                texts.append((str(line), 0.0))

        # choose highest-confidence text
        texts.sort(key=lambda x: x[1], reverse=True)
        candidate = texts[0][0] if texts else ""

        # Clean the string — keep uppercase alphanumerics and common separators
        cleaned = self._clean_plate(candidate)
        return cleaned

    def _clean_plate(self, s):
        # uppercase
        s = s.upper()
        # sometimes OCR adds spaces or punctuation; allow letters, digits, - and space
        allowed = re.compile(r'[^A-Z0-9\- ]+')
        s = allowed.sub('', s)
        # collapse multiple spaces
        s = re.sub(r'\s+', ' ', s).strip()
        return s

#!/usr/bin/env python3
import sys
from collections import deque
from dataclasses import dataclass
from typing import Optional, List
import numpy as np
import cv2

# ----------------- Optional SAM backend -----------------
SAM_AVAILABLE = False
sam_predictor = None
def _init_sam(checkpoint: str, model_type: str = "vit_b"):
    """Initialize SAM (optional)."""
    global SAM_AVAILABLE, sam_predictor
    from segment_anything import sam_model_registry, SamPredictor
    import torch
    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    sam.to("cuda" if torch.cuda.is_available() else "cpu")
    sam_predictor = SamPredictor(sam)
    SAM_AVAILABLE = True

# ----------------- MediaPipe -----------------
try:
    import mediapipe as mp
    MP_AVAILABLE = True
    mp_drawing = mp.solutions.drawing_utils
    mp_styles  = mp.solutions.drawing_styles
except Exception:
    MP_AVAILABLE = False

# ----------------- Small utils -----------------
@dataclass
class ROI:
    x: int; y: int; w: int; h: int

def select_roi_interactive(frame):
    win = "Draw ROI (Enter=OK, ESC=Cancel)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, frame.shape[1]//2, frame.shape[0]//2)
    rect = cv2.selectROI(win, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(win)
    x,y,w,h = rect
    if w>0 and h>0:
        return ROI(int(x),int(y),int(w),int(h))
    return None

def postprocess_mask(mask, dilate_px=10, close_px=7):
    m = (mask>0).astype(np.uint8)*255
    kernel_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(close_px,close_px))
    kernel_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(dilate_px,dilate_px))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel_c, iterations=1)
    m = cv2.dilate(m, kernel_d, iterations=1)
    return m

def soft_alpha(mask, ksize=25):
    ksize = max(3, ksize|1)
    if mask.dtype!=np.uint8: mask = (mask>0).astype(np.uint8)*255
    blur = cv2.GaussianBlur(mask,(ksize,ksize),0)
    return (blur.astype(np.float32)/255.0).clip(0,1)

def detect_shadows(bg, fr, subj_mask, radius=45):
    bg_hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    fr_hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    dH = cv2.absdiff(bg_hsv[...,0], fr_hsv[...,0])
    dS = cv2.absdiff(bg_hsv[...,1], fr_hsv[...,1])
    dV = cv2.subtract(bg_hsv[...,2], fr_hsv[...,2]) 
    shadow = (dH<12)&(dS<35)&(dV>20)&(dV<120)
    shadow = shadow.astype(np.uint8)*255
    near = cv2.dilate((subj_mask>0).astype(np.uint8)*255,
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius,radius)),1)
    sh = cv2.bitwise_and(shadow, near)
    return cv2.medianBlur(sh,5)

def composite(bg, fr, alpha_bg):
    if alpha_bg.ndim==2: alpha3 = np.dstack([alpha_bg]*3)
    else: alpha3 = alpha_bg
    bg = cv2.resize(bg,(fr.shape[1], fr.shape[0]))
    return (alpha3*bg.astype(np.float32) + (1.0-alpha3)*fr.astype(np.float32)).astype(np.uint8)

def draw_hud(img, lines):
    pad = 8
    font_scale = 0.6
    thickness = 1
    sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0] for t in lines] or [(1,16)]
    max_w = max(s[0] for s in sizes)
    line_h = max(s[1] for s in sizes) + 6
    box_w = min(max_w + 2*pad, img.shape[1])
    box_h = min(line_h*len(lines) + 2*pad, img.shape[0]) if lines else (2*pad+16)
    overlay = img.copy()
    cv2.rectangle(overlay, (0,0), (int(box_w), int(box_h)), (24,24,24), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    y = pad + (line_h - 6)
    for t in lines:
        cv2.putText(img, t, (pad, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (230,230,230), thickness, cv2.LINE_AA)
        y += line_h

# ----------------- Segmenters -----------------
class MPFast:
    def __init__(self):
        if not MP_AVAILABLE: raise RuntimeError("Install mediapipe")
        self.seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
    def __call__(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.seg.process(rgb)
        return (res.segmentation_mask>0.5).astype(np.uint8)*255

class SAMBox:
    def __init__(self, ckpt, model_type="vit_b"):
        _init_sam(ckpt, model_type)
    def predict(self, bgr, roi: ROI):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        sam_predictor.set_image(rgb)
        box = np.array([roi.x, roi.y, roi.x+roi.w, roi.y+roi.h])
        masks, scores, _ = sam_predictor.predict(point_coords=None, point_labels=None, box=box[None,:], multimask_output=True)
        m = masks[int(np.argmax(scores))].astype(np.uint8)*255
        return m

# ----------------- Hands with smoothing -----------------
class MPHandsStable:

    def __init__(self,
                 window_size:int=9,
                 open_th:float=4.5,
                 closed_th:float=1.0,
                 debounce_frames:int=5):
        if not MP_AVAILABLE: raise RuntimeError("Install mediapipe")
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
            model_complexity=0
        )
        self.window = deque(maxlen=window_size)
        self.OPEN_TH = open_th
        self.CLOSED_TH = closed_th
        self.debounce_frames = debounce_frames
        self._stable_state = "NONE"
        self._pending_state = None
        self._pending_count = 0

        self.TIPS = [4,8,12,16,20]
        self.PIPS = [3,6,10,14,18]
        self.MCPS = [2,5,9,13,17]

    @staticmethod
    def _dist(a, b): return np.hypot(a.x-b.x, a.y-b.y)

    def _extended_fingers(self, lm):
        ext = 0
        thumb_tip, thumb_pip, thumb_cmc = lm[4], lm[3], lm[1]
        if self._dist(thumb_tip, thumb_cmc) > self._dist(thumb_pip, thumb_cmc): ext += 1
        for tip, pip, mcp in zip(self.TIPS[1:], self.PIPS[1:], self.MCPS[1:]):
            if self._dist(lm[tip], lm[mcp]) > self._dist(lm[pip], lm[mcp]): ext += 1
        return ext

    def process(self, bgr, preview_draw=True):
        
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        # By default, return the same frame; we may draw on a copy.
        drawn = bgr if not preview_draw else bgr.copy()

        max_ext = 0
        any_hands = False

        if res.multi_hand_landmarks:
            any_hands = True
            for hand_lms in res.multi_hand_landmarks:
                ext = self._extended_fingers(hand_lms.landmark)
                max_ext = max(max_ext, ext)

                if preview_draw:
                    mp_drawing.draw_landmarks(
                        drawn,
                        hand_lms,
                        mp.solutions.hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style()
                    )

        # Use 0 if no hands detected this frame (prevents random flips)
        self.window.append(max_ext if any_hands else 0)
        avg_ext = float(np.mean(self.window)) if len(self.window)>0 else 0.0

        # Hysteresis decision
        if avg_ext >= self.OPEN_TH:
            desired = "OPEN"
        elif avg_ext <= self.CLOSED_TH:
            desired = "CLOSED"
        else:
            desired = "UNKNOWN" if any_hands else "NONE"

        # Debounce: only change stable state if desired persists
        if desired != self._stable_state and desired in ("OPEN","CLOSED"):
            if self._pending_state != desired:
                self._pending_state = desired
                self._pending_count = 1
            else:
                self._pending_count += 1
            if self._pending_count >= self.debounce_frames:
                self._stable_state = desired
                self._pending_state = None
                self._pending_count = 0
        else:
            # reset pending if we're steady or in UNKNOWN/NONE
            self._pending_state = None
            self._pending_count = 0

        return self._stable_state if any_hands else "NONE", drawn

# ----------------- Main -----------------
def main():
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--sam-checkpoint", type=str, default="", help="Path to sam_vit_*.pth for SAM backend")
    ap.add_argument("--sam-model", type=str, default="vit_b")
    ap.add_argument("--feather", type=int, default=25)
    ap.add_argument("--width", type=int, default=0, help="Optional force width (resize camera input)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)

    # Don't trust CAP_PROP_FPS; we'll measure real FPS instead.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = None

    if not cap.isOpened():
        print("[!] Could not open camera", file=sys.stderr); sys.exit(1)

    win_prev = "Preview / Setup (Landmarks)"
    win_clean = "Invisible Output"
    cv2.namedWindow(win_prev, cv2.WINDOW_NORMAL)
    cv2.namedWindow(win_clean, cv2.WINDOW_NORMAL)

    backend = "mediapipe" if MP_AVAILABLE and not args.sam_checkpoint else ("sam" if args.sam_checkpoint else "mediapipe")
    mp_seg = MPFast() if MP_AVAILABLE else None
    sam_seg = SAMBox(args.sam_checkpoint, args.sam_model) if (backend=="sam" and args.sam_checkpoint) else None
    hands = MPHandsStable(window_size=9, open_th=4.5, closed_th=1.0, debounce_frames=5) if MP_AVAILABLE else None

    state = "NEED_BG"
    background = None
    roi = None
    do_feather = True
    show_preview = True
    last_stable = "NONE"  # for HUD

    # ---------------- VIDEO WRITER (record after ROI) ----------------
    start_recording = False
    buffer_frames = []           
    buffer_start_t = None        
    fps_measured = None          
    MIN_BUFFER_FRAMES = 30       

    while True:
        ok, frame = cap.read()
        if not ok: break

        
        if args.width and frame.shape[1] != args.width:
            h = int(frame.shape[0] * (args.width / frame.shape[1]))
            frame = cv2.resize(frame, (args.width, h), interpolation=cv2.INTER_AREA)

        h,w = frame.shape[:2]

        # ---------- SEGMENT ----------
        mask = np.zeros((h,w), np.uint8)
        if backend=="mediapipe" and mp_seg is not None:
            mask = mp_seg(frame)
        elif backend=="sam" and sam_seg is not None and roi is not None:
            mask = sam_seg.predict(frame, roi)
        mask_pp = postprocess_mask(mask, 10, 7)

        # ---------- HANDS (stable + draw landmarks on preview image) ----------
        preview = frame.copy()
        gesture_state = "NONE"
        if hands is not None:
            gesture_state, preview = hands.process(preview, preview_draw=True)
            last_stable = gesture_state if gesture_state in ("OPEN","CLOSED") else last_stable

        #
        invis_on = (last_stable == "CLOSED")

        # ---------- COMPOSITE ----------
        if background is not None:
            shadow = detect_shadows(background, frame, mask_pp, 45)
            union = cv2.bitwise_or(mask_pp, shadow)
            alpha_bg = soft_alpha(union, args.feather if do_feather else 3)
            invisible_view = composite(background, frame, alpha_bg)
        else:
            invisible_view = frame.copy()

        clean = invisible_view if invis_on else frame

        # ---------- PREVIEW EDGE OVERLAY + HUD ----------
        if state in ("PREVIEW","LIVE") and show_preview:
            edge = cv2.Canny(mask_pp, 50, 150)
            overlay = preview.copy()
            overlay[edge>0] = (255,255,0)
            preview = cv2.addWeighted(preview, 0.8, overlay, 0.2, 0.0)

        lines = [
            f"State: {state}",
            f"Backend: {backend} | BG: {'ok' if background is not None else 'none'} | ROI: {'set' if roi else 'none'}",
            f"Gesture (stable): {last_stable} | (frame): {gesture_state}",
            f"Invisibility: {'ON' if invis_on else 'OFF'}",
            f"Feather: {'on' if do_feather else 'off'} (ksize={args.feather})",
            "Keys: b=BG  r=ROI  m=backend  f=feather  p=preview  q=quit"
        ]
        draw_hud(preview, lines)

        # ---------- SHOW ----------
        cv2.imshow(win_prev, preview)
        cv2.imshow(win_clean, clean)

        # ---------- WRITE SIDE-BY-SIDE VIDEO (measured-FPS) ----------
        try:
            if start_recording:
                
                if preview.shape[0] != clean.shape[0]:
                    new_h = min(preview.shape[0], clean.shape[0])
                    def _resize_to_h(img, H):
                        h0, w0 = img.shape[:2]
                        new_w = int(w0 * (H / h0))
                        return cv2.resize(img, (new_w, H), interpolation=cv2.INTER_AREA)
                    p_resized = _resize_to_h(preview, new_h)
                    c_resized = _resize_to_h(clean, new_h)
                    combined = np.hstack((p_resized, c_resized))
                else:
                    combined = np.hstack((preview, clean))

                
                if out is None:
                    if buffer_start_t is None:
                        buffer_start_t = time.time()
                    buffer_frames.append(combined)

                    
                    if len(buffer_frames) >= MIN_BUFFER_FRAMES:
                        elapsed = max(1e-6, time.time() - buffer_start_t)
                        fps_measured = len(buffer_frames) / elapsed
                        
                        fps_safe = float(max(8.0, min(24.0, fps_measured)))
                        oh, ow = combined.shape[:2]
                        out = cv2.VideoWriter(r"H:\invisi_side_by_side.mp4", fourcc, fps_safe, (ow, oh))
                        
                        for bf in buffer_frames:
                            out.write(bf)
                        buffer_frames.clear()
                else:
                    out.write(combined)
        except Exception:
            pass  

        # ---------- KEYS ----------
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('b'):
            background = frame.copy(); state = "NEED_ROI"
        elif key == ord('r'):
            roi_sel = select_roi_interactive(frame)
            if roi_sel:
                roi = roi_sel; state = "PREVIEW"
                start_recording = True  
               
                buffer_frames.clear()
                buffer_start_t = None
                fps_measured = None
                if out is not None:
                    out.release()
                    out = None
        elif key == ord('m'):
            if backend=="mediapipe":
                backend="sam"
                if SAM_AVAILABLE is False and sam_seg is None and args.sam_checkpoint:
                    sam_seg = SAMBox(args.sam_checkpoint, args.sam_model)
            else:
                backend="mediapipe"
            state = "PREVIEW" if (roi and background is not None) else state
        elif key == ord('f'):
            do_feather = not do_feather
        elif key == ord('p'):
            show_preview = not show_preview

        if state=="NEED_ROI" and roi is None and background is not None:
            state = "NEED_ROI"
        if state in ("NEED_BG","NEED_ROI") and background is not None and roi is not None:
            state = "PREVIEW"
        if state=="PREVIEW" and background is not None and roi is not None:
            state = "LIVE"

    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

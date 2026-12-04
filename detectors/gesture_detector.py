import math
import mediapipe as mp

# MediaPipe Hands topology indices
WRIST = 0
INDEX_TIP, INDEX_PIP, INDEX_MCP = 8, 6, 5
MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP = 12, 10, 9
RING_TIP, RING_PIP = 16, 14
PINKY_TIP, PINKY_PIP = 20, 18

class GestureDetector:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.75,
            min_tracking_confidence=0.65
        )
        self.connections = self.mp_hands.HAND_CONNECTIONS
        self.drawing_utils = mp.solutions.drawing_utils
        self.drawing_styles = mp.solutions.drawing_styles

    def process_frame(self, rgb_frame):
        return self.hands.process(rgb_frame)

    @staticmethod
    def _dist(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    @staticmethod
    def _is_extended(landmarks, tip_idx, pip_idx):
        # works at any hand angle
        return GestureDetector._dist(landmarks[tip_idx], landmarks[WRIST]) > (
            GestureDetector._dist(landmarks[pip_idx], landmarks[WRIST]) * 1.15
        )

    @staticmethod
    def _is_curled(landmarks, tip_idx, pip_idx):
        return GestureDetector._dist(landmarks[tip_idx], landmarks[WRIST]) < (
            GestureDetector._dist(landmarks[pip_idx], landmarks[WRIST]) * 1.05
        )

    @staticmethod
    def get_valid_hand(results, min_score=0.70, min_palm_size=0.06):
        """Filters out faces and small background false positives."""
        if not results.multi_hand_landmarks or not results.multi_handedness:
            return None

        hand_lms = results.multi_hand_landmarks[0]
        handedness = results.multi_handedness[0]

        if handedness.classification[0].score < min_score:
            return None

        palm_size = GestureDetector._dist(
            hand_lms.landmark[WRIST], hand_lms.landmark[MIDDLE_MCP]
        )
        if palm_size < min_palm_size:
            return None

        return hand_lms

    @staticmethod
    def is_index_pointing(landmarks):
        """Index extended upward, other fingers curled."""
        index_up = (
            landmarks[INDEX_TIP].y < landmarks[INDEX_PIP].y
            and GestureDetector._is_extended(landmarks, INDEX_TIP, INDEX_PIP)
        )
        middle_curled = GestureDetector._is_curled(landmarks, MIDDLE_TIP, MIDDLE_PIP)
        ring_curled = GestureDetector._is_curled(landmarks, RING_TIP, RING_PIP)
        pinky_curled = GestureDetector._is_curled(landmarks, PINKY_TIP, PINKY_PIP)
        return index_up and middle_curled and ring_curled and pinky_curled

    @staticmethod
    def is_pointing_down(landmarks):
        """Index extended clearly downward, other fingers curled."""
        index_extended = GestureDetector._is_extended(landmarks, INDEX_TIP, INDEX_PIP)
        dy = landmarks[INDEX_TIP].y - landmarks[INDEX_MCP].y
        dx = abs(landmarks[INDEX_TIP].x - landmarks[INDEX_MCP].x)
        pointing_down = (
            landmarks[INDEX_TIP].y > landmarks[INDEX_PIP].y > landmarks[INDEX_MCP].y
            and dy > dx
        )
        middle_curled = GestureDetector._is_curled(landmarks, MIDDLE_TIP, MIDDLE_PIP)
        ring_curled = GestureDetector._is_curled(landmarks, RING_TIP, RING_PIP)
        pinky_curled = GestureDetector._is_curled(landmarks, PINKY_TIP, PINKY_PIP)
        return index_extended and pointing_down and middle_curled and ring_curled and pinky_curled

    @staticmethod
    def is_whole_hand_open(landmarks):
        """All four fingers extended upward."""
        return (
            landmarks[INDEX_TIP].y < landmarks[INDEX_PIP].y
            and landmarks[MIDDLE_TIP].y < landmarks[MIDDLE_PIP].y
            and landmarks[RING_TIP].y < landmarks[RING_PIP].y
            and landmarks[PINKY_TIP].y < landmarks[PINKY_PIP].y
            and GestureDetector._is_extended(landmarks, INDEX_TIP, INDEX_PIP)
            and GestureDetector._is_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP)
            and GestureDetector._is_extended(landmarks, RING_TIP, RING_PIP)
            and GestureDetector._is_extended(landmarks, PINKY_TIP, PINKY_PIP)
        )

    @staticmethod
    def is_peace_sign(landmarks):
        """Index and middle extended upward, ring and pinky curled."""
        index_up = (
            landmarks[INDEX_TIP].y < landmarks[INDEX_PIP].y
            and GestureDetector._is_extended(landmarks, INDEX_TIP, INDEX_PIP)
        )
        middle_up = (
            landmarks[MIDDLE_TIP].y < landmarks[MIDDLE_PIP].y
            and GestureDetector._is_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP)
        )
        ring_curled = GestureDetector._is_curled(landmarks, RING_TIP, RING_PIP)
        pinky_curled = GestureDetector._is_curled(landmarks, PINKY_TIP, PINKY_PIP)
        return index_up and middle_up and ring_curled and pinky_curled
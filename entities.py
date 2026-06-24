

import time
import random

# ── Menu ─────────────────────────────────────────────────────
MENU = {
    "burger":  {"price": 8,  "prep_time": 20, "emoji": "🍔", "category": "main"},
    "pizza":   {"price": 12, "prep_time": 30, "emoji": "🍕", "category": "main"},
    "pasta":   {"price": 10, "prep_time": 25, "emoji": "🍝", "category": "main"},
    "salad":   {"price": 6,  "prep_time": 12, "emoji": "🥗", "category": "starter"},
    "soup":    {"price": 5,  "prep_time": 14, "emoji": "🍲", "category": "starter"},
    "water":   {"price": 1,  "prep_time": 3,  "emoji": "💧", "category": "drink"},
    "juice":   {"price": 3,  "prep_time": 6,  "emoji": "🧃", "category": "drink"},
    "coffee":  {"price": 4,  "prep_time": 8,  "emoji": "☕", "category": "drink"},
    "steak":   {"price": 20, "prep_time": 35, "emoji": "🥩", "category": "premium"},
    "lobster": {"price": 30, "prep_time": 40, "emoji": "🦞", "category": "premium"},
}

SIM_TIME_SCALE = 10

# ── Order text parser ─────────────────────────────────────────
ORDER_KEYWORDS = {
    "burger": "burger", "hamburger": "burger", "cheeseburger": "burger",
    "pizza": "pizza", "pizz": "pizza", "pie": "pizza", "pepperoni": "pizza",
    "pasta": "pasta", "spaghetti": "pasta", "noodle": "pasta", "noodles": "pasta",
    "salad": "salad", "greens": "salad",
    "soup": "soup", "broth": "soup", "stew": "soup",
    "water": "water", "h2o": "water",
    "juice": "juice", "lemonade": "juice",
    "coffee": "coffee", "espresso": "coffee", "latte": "coffee",
    "cappuccino": "coffee", "americano": "coffee",
    "steak": "steak", "beef": "steak", "ribeye": "steak",
    "lobster": "lobster", "seafood": "lobster", "prawn": "lobster",
}

_FILLERS = {
    "i", "want", "would", "like", "give", "me", "can", "get",
    "please", "have", "a", "an", "the", "some", "order",
    "also", "and", "with", "too", "as", "well", "just", "only",
}


def parse_order_text(text):
    text = text.lower().strip()
    for ch in ".,!?':;\"":
        text = text.replace(ch, " ")
    found = []
    tokens = [t for t in text.split() if t not in _FILLERS]
    for token in tokens:
        if token in ORDER_KEYWORDS:
            item = ORDER_KEYWORDS[token]
            if item not in found:
                found.append(item)
            continue
        for kw, item in ORDER_KEYWORDS.items():
            if item in found:
                continue
            if len(token) >= 4 and (token in kw or kw in token):
                found.append(item)
                break
    return found


# ── Busy hour ─────────────────────────────────────────────────
def is_busy_hour():
    """Alternates every 90 seconds for simulation variety."""
    return (int(time.time() / 90) % 2) == 1


# ── OrderItem ─────────────────────────────────────────────────
class OrderItem:
    def __init__(self, item_name, table_id):
        self.item_name   = item_name
        self.table_id    = table_id
        self.time_placed = time.time()
        self.is_ready    = False
        self.is_served   = False
        self.prep_time   = MENU[item_name]["prep_time"]
        self.price       = MENU[item_name]["price"]

    def get_wait_time(self):
        return time.time() - self.time_placed

    def __repr__(self):
        return f"OrderItem({self.item_name}, T{self.table_id})"


# ── Customer ──────────────────────────────────────────────────
CUSTOMER_NAMES = [
    "Alice", "Bob", "Carlos", "Diana", "Ethan",
    "Fiona", "George", "Hannah", "Ivan", "Julia",
    "Kevin", "Laura", "Mike", "Nina", "Omar",
]


class Customer:
    def __init__(self, is_premium=False):
        self.name             = random.choice(CUSTOMER_NAMES)
        self.is_premium       = is_premium
        self.seated_time      = time.time()
        self.satisfaction     = 100
        self.complaint_count  = 0
        self.orders           = []
        self.total_bill       = 0
        self.mood             = "happy"
        self.busy_hour        = is_busy_hour()
        self.last_decay_time  = time.time()
        self.last_complaint_time = 0   # real time of last complaint trigger

    def update_satisfaction(self, delta):
        self.satisfaction = max(0, min(100, self.satisfaction + delta))
        if self.satisfaction >= 70:
            self.mood = "happy"
        elif self.satisfaction >= 40:
            self.mood = "neutral"
        else:
            self.mood = "unhappy"

    def get_wait_minutes(self):
        """
        Returns simulated wait time in minutes.
        Uses SIM_TIME_SCALE so thresholds are reachable in a sim session.
        Capped at 30 sim-minutes to stay within CSV training range.
        """
        real_elapsed = time.time() - self.seated_time
        sim_seconds  = real_elapsed * SIM_TIME_SCALE
        return min(sim_seconds / 60.0, 30.0)

    def trigger_complaint(self):
        """Register a formal complaint event."""
        self.complaint_count += 1
        self.update_satisfaction(-10)
        self.last_complaint_time = time.time()


# ── Table ─────────────────────────────────────────────────────
class Table:
    def __init__(self, table_id, row, col, is_premium=False):
        self.table_id      = table_id
        self.row           = row
        self.col           = col
        self.is_premium    = is_premium
        self.state         = "empty"
        self.customer      = None
        self.orders        = []
        self.served_orders = []
        self.popup_text    = None
        self.popup_timer   = 0
        self.wave_flag     = False
        self.text_input    = ""
        self.input_active  = False
        self.sit_time      = None
        self.last_decay    = time.time()

        # ML outputs updated each tick
        self.nb_complaint_prob  = 0.0
        self.nb_explanation     = ""
        self.kmeans_label       = ""
        self.kmeans_color_key   = "regular"

        self.final_review         = None
        self.review_display_timer = 0

    def seat_customer(self, customer):
        self.customer      = customer
        self.state         = "occupied"
        self.sit_time      = time.time()
        self.last_decay    = time.time()
        self.orders        = []
        self.served_orders = []
        self.popup_text    = None
        self.wave_flag     = False
        self.text_input    = ""
        self.input_active  = False
        self.final_review  = None
        self.review_display_timer = 0
        self.nb_complaint_prob    = 0.0
        self.nb_explanation       = ""
        self.kmeans_label         = ""
        self.kmeans_color_key     = "regular"
        customer.orders     = []
        customer.total_bill = 0

    def clear(self):
        self.customer      = None
        self.state         = "empty"
        self.orders        = []
        self.served_orders = []
        self.popup_text    = None
        self.popup_timer   = 0
        self.wave_flag     = False
        self.text_input    = ""
        self.input_active  = False
        self.sit_time      = None
        self.nb_complaint_prob = 0.0
        self.nb_explanation    = ""
        self.kmeans_label      = ""
        self.kmeans_color_key  = "regular"

    def set_popup(self, text, duration=240):
        self.popup_text  = text
        self.popup_timer = duration

    def tick_popup(self):
        if self.popup_timer > 0:
            self.popup_timer -= 1
            if self.popup_timer == 0:
                self.popup_text = None
        if self.review_display_timer > 0:
            self.review_display_timer -= 1

    def satisfaction_decay(self, nb_predictor, is_busy):
        """
        Decay satisfaction while customer is waiting for food.
        Decay interval and complaint threshold are driven by Naive Bayes.

        Timing note: wait_minutes uses sim-time (10x), so thresholds
        derived from the CSV (14-18 sim-minutes) are reached in
        ~85-110 real seconds — noticeable within a play session.
        """
        if not self.customer or self.state != "waiting":
            return

        now = time.time()

        # ── Satisfaction decay ────────────────────────────────
        # Real-time interval: 4s busy / 6s quiet.
        # VIP customers are 30% more patient.
        interval = 4 if is_busy else 6
        if self.customer.is_premium:
            interval = int(interval * 1.3)

        if now - self.last_decay >= interval:
            decay = -4 if is_busy else -3
            self.customer.update_satisfaction(decay)
            self.last_decay = now

        # ── NB complaint trigger ──────────────────────────────
        # Threshold comes from trained NB model; cooldown prevents
        # the same customer filing a complaint every few seconds.
        wait_sim_min = self.customer.get_wait_minutes()
        threshold    = nb_predictor.get_risk_threshold(is_busy)
        cooldown     = 30   # real seconds between consecutive complaints

        if (wait_sim_min >= threshold
                and (now - self.customer.last_complaint_time) >= cooldown):
            self.customer.trigger_complaint()
            self.set_popup(
                f"😠 {self.customer.name} complained!  "
                f"Wait: {wait_sim_min:.1f}m  threshold: {threshold:.1f}m",
                480
            )

    @property
    def priority_score(self):
        if not self.customer:
            return 999
        score = 0
        if self.customer.is_premium:        score -= 500
        if self.customer.mood == "unhappy": score -= 80
        elif self.customer.mood == "neutral": score -= 20
        if self.sit_time:
            score -= int((time.time() - self.sit_time) / 10)
        return score

    def __repr__(self):
        return f"Table({self.table_id}, state={self.state})"


# ── Robot ─────────────────────────────────────────────────────
class Robot:
    def __init__(self, start_row, start_col):
        self.row            = start_row
        self.col            = start_col
        self.start_row      = start_row
        self.start_col      = start_col
        self.path           = []
        self.path_index     = 0
        self.is_moving      = False
        self.carrying       = []
        self.delivery_queue = []
        self.target_table   = None
        self.task           = None
        self.visited_cells  = []
        self.expression     = "😐"
        self.expression_timer    = 0
        self.total_deliveries    = 0
        self.total_steps         = 0
        self._pending_items      = None

    def set_path(self, path, visited=None):
        self.path          = path
        self.visited_cells = visited or []
        self.path_index    = 0
        self.is_moving     = bool(path)

    def move_one_step(self):
        if self.path_index < len(self.path):
            self.row, self.col = self.path[self.path_index]
            self.path_index   += 1
            self.total_steps  += 1
        else:
            self.is_moving = False

    def set_expression(self, expr, duration=60):
        self.expression       = expr
        self.expression_timer = duration

    def tick_expression(self):
        if self.expression_timer > 0:
            self.expression_timer -= 1
            if self.expression_timer == 0:
                self.expression = "😐"

    def is_at(self, row, col):
        return self.row == row and self.col == col

    def __repr__(self):
        return f"Robot(pos=({self.row},{self.col}), task={self.task})"
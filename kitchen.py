
import time
from entities import MENU


class KitchenQueue:
    def __init__(self):
        self.queue        = []
        self.total_served = 0
        self._last_prune  = time.time()

    def add_order(self, order_item, table_id):
        order_item.table_id    = table_id
        order_item.time_placed = time.time()
        order_item.is_ready    = False
        order_item.is_served   = False
        self.queue.append(order_item)

    def tick(self):
        now = time.time()
        for item in self.queue:
            if not item.is_ready and not item.is_served:
                if (now - item.time_placed) >= item.prep_time:
                    item.is_ready = True
        # Prune served items every 30 seconds
        if now - self._last_prune > 30:
            self.queue       = [o for o in self.queue if not o.is_served]
            self._last_prune = now

    def active_queue(self):
        active = [o for o in self.queue if not o.is_served]
        return sorted(active, key=lambda o: (0 if o.is_ready else 1, o.time_placed))

    def get_ready_for_table(self, table_id):
        return [o for o in self.queue
                if o.table_id == table_id and o.is_ready and not o.is_served]

    def get_pending_for_table(self, table_id):
        return [o for o in self.queue
                if o.table_id == table_id and not o.is_ready and not o.is_served]

    def total_active(self):
        return len(self.active_queue())

    def time_remaining(self, order_item):
        elapsed = time.time() - order_item.time_placed
        return max(0.0, order_item.prep_time - elapsed)

    def load_level(self):
        n = self.total_active()
        if n >= 7:   return "overloaded"
        elif n >= 4: return "busy"
        return "ok"

    def mark_served(self, order_item):
        order_item.is_served = True
        self.total_served   += 1
        if order_item in self.queue:
            self.queue.remove(order_item)

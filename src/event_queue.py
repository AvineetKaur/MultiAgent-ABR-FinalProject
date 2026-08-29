import heapq


class EventQueue:
    """
    Priority queue for scheduling simulation events.

    Events are always processed in chronological order based on
    their event_time. If multiple events occur at the same time,
    event_counter preserves their insertion order.
    """
    def __init__(self):
        self.events = []

        self.current_time_sec = 0
        self.previous_event_time_sec = 0

        self.event_counter = 0

        # Stores queue activity for later JSON/CSV output
        self.logs = []

    def add_event(self, event):
        """
        Add an event to the priority queue.
        """
        queue_size_before = len(self.events)

        heapq.heappush(
            self.events,
            (
                event.event_time,
                self.event_counter,
                event
            )
        )

        self.logs.append({
            "source": "event_queue",
            "action": "EVENT_ADDED",
            "event_type": event.event_type,
            "event_time": event.event_time,
            "request_id": getattr(event, "request_id", None),
            "requester_id": event.requester_id,
            "receiver_id": event.receiver_id,
            "event_counter": self.event_counter,
            "queue_size_before": queue_size_before,
            "queue_size_after": len(self.events),
            "current_simulation_time": self.current_time_sec
        })

        print(
            f"[QUEUE ADD] "
            f"time={event.event_time:.3f} | "
            f"type={event.event_type} | "
            f"request={getattr(event, 'request_id', '-')} | "
            f"from={event.requester_id} | "
            f"to={event.receiver_id} | "
            f"queue_size={len(self.events)}"
        )

        self.event_counter += 1

    def get_next_event(self):

        """
        Remove and return the earliest event.
        """

        if not self.events:
            return None

        queue_size_before = len(self.events)

        event_time, event_counter, event = heapq.heappop(
            self.events
        )

        self.previous_event_time_sec = (
            self.current_time_sec
        )

        self.current_time_sec = event_time

        elapsed_time = (
            self.current_time_sec
            - self.previous_event_time_sec
        )

        self.logs.append({
            "source": "event_queue",
            "action": "EVENT_REMOVED",
            "event_type": event.event_type,
            "event_time": event.event_time,
            "request_id": getattr(event, "request_id", None),
            "requester_id": event.requester_id,
            "receiver_id": event.receiver_id,
            "event_counter": event_counter,
            "queue_size_before": queue_size_before,
            "queue_size_after": len(self.events),
            "previous_simulation_time": self.previous_event_time_sec,
            "current_simulation_time": self.current_time_sec,
            "elapsed_time": elapsed_time
        })

        print(
            f"[QUEUE REMOVE] "
            f"time={event.event_time:.3f} | "
            f"elapsed={elapsed_time:.3f} | "
            f"type={event.event_type} | "
            f"request={getattr(event, 'request_id', '-')} | "
            f"from={event.requester_id} | "
            f"to={event.receiver_id} | "
            f"queue_size={len(self.events)}"
        )
        return event
    
    def peek_next_event(self):
        """
        Return the next event without removing it.
        """

        if not self.events:
            return None

        return self.events[0][2]

    def has_events(self):
        """
        Returns True if there are events waiting to be processed.
        """

        return len(self.events) > 0

    def is_empty(self):
        """
        Returns True if the queue is empty.
        """

        return len(self.events) == 0

    def get_elapsed_time(self):
        return (
            self.current_time_sec
            - self.previous_event_time_sec
        )
    def size(self):
        """
        Returns the number of queued events.
        """

        return len(self.events)

    def clear(self):
        """
        Removes all events from the queue.
        """

        self.events.clear()
        self.logs.clear()

        self.current_time_sec = 0
        self.previous_event_time_sec = 0
        self.event_counter = 0
    def __len__(self):
        return len(self.events)
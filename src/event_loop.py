class EventLoop:
    """
    Controls the discrete-event simulation.

    Responsibilities:
    1. Get the earliest event from the EventQueue.
    2. Advance playback for RealClient objects.
    3. Find the event receiver.
    4. Call the receiver's event-specific handler.
    5. Add any newly generated events back to the EventQueue.
    """

    def __init__(
        self,
        event_queue,
        components=None,
        real_clients=None,
        max_simulation_time_sec=None,
        max_processed_events=None,
        debug=True
    ):
        """
        Parameters
        ----------
        event_queue:
            EventQueue used by the simulator.

        components:
            Dictionary mapping component IDs to component objects.

            Example:
            {
                "client_1": real_client,
                "edge_server_1": edge_server,
                "remote_server_1": remote_server
            }

        real_clients:
            Dictionary containing RealClient objects whose playback
            must advance as simulation time moves.

            Example:
            {
                "client_1": real_client
            }

        max_simulation_time_sec:
            Optional maximum simulation time.

        max_processed_events:
            Optional maximum number of events.

        debug:
            Print event-processing information when True.
        """

        self.event_queue = event_queue

        self.components = components or {}
        self.real_clients = real_clients or {}

        self.max_simulation_time_sec = max_simulation_time_sec
        self.max_processed_events = max_processed_events

        self.debug = debug

        self.processed_event_count = 0
        self.is_running = False
        self.stop_requested = False

        self.logs = []

    # -------------------------------------------------
    # Component registration
    # -------------------------------------------------

    def register_component(self, component_id, component):
        """
        Register a component that can receive events.
        """

        if not component_id:
            raise ValueError(
                "Component ID cannot be empty."
            )

        if component is None:
            raise ValueError(
                f"Component '{component_id}' cannot be None."
            )

        if component_id in self.components:
            raise ValueError(
                f"Component '{component_id}' is already registered."
            )

        self.components[component_id] = component

    def register_real_client(self, client_id, client):
        """
        Register a RealClient as both:

        1. An event receiver.
        2. A playback-owning component.
        """

        self.register_component(
            component_id=client_id,
            component=client
        )

        if not hasattr(client, "consume_video"):
            raise TypeError(
                f"RealClient '{client_id}' must implement "
                f"consume_video()."
            )

        self.real_clients[client_id] = client

    # -------------------------------------------------
    # Scheduling
    # -------------------------------------------------

    def schedule_event(self, event):
        """
        Add one event to the EventQueue.
        """

        if event is None:
            return

        required_attributes = (
            "event_time",
            "requester_id",
            "receiver_id"
        )

        for attribute in required_attributes:
            if not hasattr(event, attribute):
                raise AttributeError(
                    f"Event is missing required attribute "
                    f"'{attribute}'."
                )

        if event.event_time < self.event_queue.current_time_sec:
            raise ValueError(
                f"Cannot schedule event at time "
                f"{event.event_time}. Current simulation time is "
                f"{self.event_queue.current_time_sec}."
            )

        self.event_queue.add_event(event)

    def schedule_generated_events(self, generated_events):
        """
        Schedule events returned by an event handler.

        A handler may return:

        None
        one event
        list of events
        tuple of events
        set of events
        """

        if generated_events is None:
            return

        if isinstance(
            generated_events,
            (list, tuple, set)
        ):
            for event in generated_events:
                self.schedule_event(event)

            return

        self.schedule_event(generated_events)

    # -------------------------------------------------
    # Playback advancement
    # -------------------------------------------------

    def advance_real_clients(
        self,
        elapsed_time_sec,
        current_time_sec
    ):
        """
        Advance playback for all RealClient objects whenever
        simulation time moves forward.
        """

        if elapsed_time_sec < 0:
            raise ValueError(
                "Elapsed time cannot be negative."
            )

        if elapsed_time_sec == 0:
            return

        for client_id, client in self.real_clients.items():

            unconsumed_time_sec = client.consume_video(
                playback_time=elapsed_time_sec,
                current_time_sec=current_time_sec
            )

            self.logs.append({
                "source": "event_loop",
                "action": "PLAYBACK_ADVANCED",
                "client_id": client_id,
                "elapsed_time_sec": elapsed_time_sec,
                "current_time_sec": current_time_sec,
                "unconsumed_time_sec": unconsumed_time_sec,
                "playback_started": getattr(
                    client,
                    "playback_started",
                    None
                ),
                "is_stalling": getattr(
                    client,
                    "is_stalling",
                    None
                ),
                "playback_position_sec": getattr(
                    client,
                    "playback_position_sec",
                    None
                ),
                "buffer_level_sec": getattr(
                    client,
                    "buffer_level",
                    None
                )
            })

    # -------------------------------------------------
    # Receiver lookup
    # -------------------------------------------------

    def get_receiver(self, event):
        """
        Find the receiving component using event.receiver_id.
        """

        receiver = self.components.get(
            event.receiver_id
        )

        if receiver is None:
            raise ValueError(
                f"No registered component found for "
                f"receiver_id='{event.receiver_id}'."
            )

        return receiver

    # -------------------------------------------------
    # Separate event dispatch
    # -------------------------------------------------

    def dispatch_event(self, event):
        """
        Dispatch the event to its dedicated handler method.

        Examples:

        ConnectionRequestEvent
            -> handle_connection_request_event()

        MPDResponseEvent
            -> handle_mpd_response_event()
        """

        receiver = self.get_receiver(event)

        event_class_name = event.__class__.__name__

        if event_class_name == "ConnectionRequestEvent":

            return self.call_event_handler(
                receiver=receiver,
                handler_name="handle_connection_request_event",
                event=event
            )

        elif event_class_name == "ConnectionAcceptedEvent":

            return self.call_event_handler(
                receiver=receiver,
                handler_name="handle_connection_accepted_event",
                event=event
            )

        elif event_class_name == "ConnectionEstablishedEvent":

            return self.call_event_handler(
                receiver=receiver,
                handler_name="handle_connection_established_event",
                event=event
            )

        elif event_class_name == "MPDRequestEvent":

            return self.call_event_handler(
                receiver=receiver,
                handler_name="handle_mpd_request_event",
                event=event
            )

        elif event_class_name == "MPDReceivedEvent":

            return self.call_event_handler(
                receiver=receiver,
                handler_name="handle_mpd_received_event",
                event=event
            )

        elif event_class_name == "SegmentRequestEvent":

            return self.call_event_handler(
                receiver=receiver,
                handler_name="handle_segment_request_event",
                event=event
            )

        elif event_class_name == "SegmentReceivedEvent":

            return self.call_event_handler(
                receiver=receiver,
                handler_name="handle_segment_received_event",
                event=event
            )

        elif event_class_name == "SegmentDeadlineCheckEvent":

            return self.call_event_handler(
                receiver=receiver,
                handler_name="handle_segment_deadline_check_event",
                event=event
            )

        elif event_class_name == "CacheStoreEvent":

            return self.call_event_handler(
                receiver=receiver,
                handler_name="handle_cache_store_event",
                event=event
            )

        elif event_class_name == "CacheStoreResponseEvent":

            return self.call_event_handler(
                receiver=receiver,
                handler_name="handle_cache_store_response_event",
                event=event
            )

        elif event_class_name == "ClientSegmentReceivedEvent":

            return self.call_event_handler(
                receiver=receiver,
                handler_name="handle_segment_received_event",
                event=event
            )

        elif event_class_name == "PrefetchRequestEvent":

            return self.call_event_handler(
                receiver=receiver,
                handler_name="handle_prefetch_request_event",
                event=event
            )

        else:
            raise ValueError(
                f"Unsupported event type: "
                f"'{event_class_name}'."
            )

    def call_event_handler(
        self,
        receiver,
        handler_name,
        event
    ):
        """
        Call one specific event-handler method on the receiver.
        """

        handler = getattr(
            receiver,
            handler_name,
            None
        )

        if handler is None:
            raise AttributeError(
                f"Component '{event.receiver_id}' does not "
                f"implement '{handler_name}()' for event "
                f"'{event.__class__.__name__}'."
            )

        self.logs.append({
            "source": "event_loop",
            "action": "EVENT_DISPATCHED",
            "event_class": event.__class__.__name__,
            "event_time": event.event_time,
            "requester_id": event.requester_id,
            "receiver_id": event.receiver_id,
            "handler_name": handler_name
        })

        if self.debug:
            print(
                f"[EVENT DISPATCH] "
                f"time={event.event_time:.3f} | "
                f"event={event.__class__.__name__} | "
                f"from={event.requester_id} | "
                f"to={event.receiver_id} | "
                f"handler={handler_name}"
            )

        return handler(event)

    # -------------------------------------------------
    # Event processing
    # -------------------------------------------------

    def process_event(self, event):
        """
        Process one event and schedule any events generated
        by its handler.
        """

        generated_events = self.dispatch_event(event)

        self.schedule_generated_events(
            generated_events
        )

        self.processed_event_count += 1

        self.logs.append({
            "source": "event_loop",
            "action": "EVENT_PROCESSED",
            "event_class": event.__class__.__name__,
            "event_time": event.event_time,
            "requester_id": event.requester_id,
            "receiver_id": event.receiver_id,
            "processed_event_count":
                self.processed_event_count,
            "queue_size_after_processing":
                self.event_queue.size()
        })

    # -------------------------------------------------
    # Stop conditions
    # -------------------------------------------------

    def should_stop(self):
        """
        Determine whether the EventLoop should stop.
        """

        if self.stop_requested:
            return True

        if (
            self.max_processed_events is not None
            and self.processed_event_count
            >= self.max_processed_events
        ):
            return True

        next_event = (
            self.event_queue.peek_next_event()
        )

        if (
            next_event is not None
            and self.max_simulation_time_sec is not None
            and next_event.event_time
            > self.max_simulation_time_sec
        ):
            return True

        return False

    def request_stop(self):
        """
        Request that the EventLoop stop after the current event.
        """

        self.stop_requested = True

    # -------------------------------------------------
    # Main loop
    # -------------------------------------------------

    def run(self):
        """
        Start and run the simulation.
        """

        if self.is_running:
            raise RuntimeError(
                "EventLoop is already running."
            )

        self.is_running = True
        self.stop_requested = False

        if self.debug:
            print()
            print("=" * 50)
            print("EVENT LOOP STARTED")
            print("=" * 50)

        try:

            while self.event_queue.has_events():

                if self.should_stop():
                    break

                event = (
                    self.event_queue.get_next_event()
                )

                if event is None:
                    break

                current_time_sec = (
                    self.event_queue.current_time_sec
                )

                elapsed_time_sec = (
                    self.event_queue.get_elapsed_time()
                )

                # Playback advances before the event at the
                # current simulation time is processed.
                self.advance_real_clients(
                    elapsed_time_sec=elapsed_time_sec,
                    current_time_sec=current_time_sec
                )

                self.process_event(event)

        finally:
            self.is_running = False

        summary = self.get_summary()

        self.logs.append({
            "source": "event_loop",
            "action": "EVENT_LOOP_STOPPED",
            **summary
        })

        if self.debug:
            print()
            print("=" * 50)
            print("EVENT LOOP STOPPED")
            print("=" * 50)
            print(
                f"Processed events: "
                f"{summary['processed_event_count']}"
            )
            print(
                f"Final simulation time: "
                f"{summary['final_simulation_time_sec']}"
            )
            print(
                f"Events remaining: "
                f"{summary['events_remaining']}"
            )

        return summary

    # -------------------------------------------------
    # Utility methods
    # -------------------------------------------------

    def get_summary(self):
        """
        Return a summary of the current simulation state.
        """

        return {
            "processed_event_count":
                self.processed_event_count,

            "final_simulation_time_sec":
                self.event_queue.current_time_sec,

            "events_remaining":
                self.event_queue.size(),

            "stopped_manually":
                self.stop_requested,

            "max_simulation_time_sec":
                self.max_simulation_time_sec,

            "max_processed_events":
                self.max_processed_events
        }

    def reset(self, clear_queue=True):
        """
        Reset EventLoop runtime state.

        Registered components are preserved.
        """

        self.processed_event_count = 0
        self.is_running = False
        self.stop_requested = False

        self.logs.clear()

        if clear_queue:
            self.event_queue.clear()
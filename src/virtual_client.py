import json
import math
from collections import deque
from pathlib import Path

from src.constants import AGENTS_OUTPUT, classify_network_context
from src.socket_model import Socket
from src.events.segment_request_event import SegmentRequestEvent
from src.events.prefetch_request_event import PrefetchRequestEvent
from src.events.cache_store_response_event import CacheStoreResponseEvent
class VirtualClient:
    def __init__(
        self,
        virtual_client_id,
        client_id,
        edge_server_id,
        ip_address="127.0.0.1",
        port=None,
        apply_recommended_weights=False,
        weight_advisor_trigger=None,
        output_root=AGENTS_OUTPUT):

        # Identity
        self.virtual_client_id = virtual_client_id
        self.client_id = client_id
        self.edge_server_id = edge_server_id

        # Socket owned by the Virtual Client
        self.virtual_client_socket = Socket(
            owner_id=virtual_client_id,
            ip_address=ip_address,
            port=port
        )

        # Prefetch cache
        self.cached_segments = {}
        self.max_cached_segments = 5
        self.prefetch_lookahead_count = 2


        self.prefetch_requests_issued = 0
        self.cache_full_stop_count = 0

        # Used to generate unique ids for PrefetchRequestEvents.
        self.request_counter = 1

        # Quality-switch tracking
        self.quality_switch_count = 0
        self.upward_switch_count = 0
        self.downward_switch_count = 0
        self.quality_switch_magnitudes = []
        self.last_selected_bitrate_kbps = None

    
        self.quality_history = deque(maxlen=5)

        
        self.upscale_energy_slope_per_tier = 0.5
        self.downscale_energy_slope_per_tier = 0.25

        self.switch_cost_weight = 1.0
        self.stall_weight = 1.0
        self.energy_weight = 1.0
        self.marginal_utility_threshold = 0.1

        self.applied_weight_reasoning = {}

        self.forced_downgrade_count = 0

        self.decision_count = 0
        self.adaptation_interval_segments = 5

        
        self.context_by_segment_id = {}

        self.weights_by_segment_id = {}

        self.forced_downgrade_by_segment_id = {}

        # ABR variables
        self.bandwidth_history = []
        self.abr_decision_logs = []
        self.throughput_history = []

        # ABR configuration
        self.low_buffer_threshold = 4
        self.high_buffer_threshold = 12
        self.safety_factor = 0.8
        self.bandwidth_history_window = 5

        self.low_buffer_scale_factor = 0.6
        self.medium_buffer_scale_factor = 0.9
        self.high_buffer_scale_factor = 1.15

        # Connection state
        self.connected_to_edge_server = False

        # MPD / video metadata
        self.video_name = None
    
        self.available_qualities = [350, 700, 1400, 2800, 5600, 10500]

        self.segment_duration = None
        self.total_segments = 0
        self.next_segment_id = 1

        # Playback state
        self.playback_position_sec = 0
        self.playback_started = False

        # Bandwidth estimation state
        self.last_measured_bandwidth_kbps = None

        # Virtual Client logs
        self.logs = []

      
        self.apply_recommended_weights = apply_recommended_weights

       
        self.weight_advisor_trigger = weight_advisor_trigger

        
        self.output_root = output_root

        if apply_recommended_weights:
            self.load_recommended_weights()

    def load_recommended_weights(self):
        """
        Load the Weight Advisor's most recent recommendation for this
        client from output/recommended_weights/<client_id>.json, if it
        exists, overriding the hardcoded defaults set above. Any field
        left null in that file (e.g. because there wasn't enough
        session history for that agent yet) is skipped, leaving the
        hardcoded default for just that field in place. Safe to call
        even if no recommendation file exists yet -- it simply logs
        that and leaves every default untouched.
        """

        recommended_weights_path = (
            Path(self.output_root) / "recommended_weights" /
            f"{self.client_id}.json"
        )

        if not recommended_weights_path.exists():
            self.logs.append({
                "action": "RECOMMENDED_WEIGHTS_NOT_FOUND",
                "client_id": self.client_id,
                "path": str(recommended_weights_path)
            })

            return

        with recommended_weights_path.open(
            "r", encoding="utf-8"
        ) as f:
            recommendation = json.load(f)

        self._apply_weight_overrides(
            recommendation,
            log_action="RECOMMENDED_WEIGHTS_APPLIED"
        )

    def maybe_adapt_weights_from_context(self, estimated_throughput):
    

        if not self.apply_recommended_weights:
            return

        if self.decision_count % self.adaptation_interval_segments != 0:
            return

        network_context = classify_network_context(estimated_throughput)

        if network_context is None:
            return

        if self.weight_advisor_trigger is not None:
            try:
                self.weight_advisor_trigger(self.client_id, network_context)
            except Exception as error:
                self.logs.append({
                    "action": "WEIGHT_ADVISOR_TRIGGER_FAILED",
                    "client_id": self.client_id,
                    "network_context": network_context,
                    "decision_count": self.decision_count,
                    "error": str(error)
                })

        context_weights_path = (
            Path(self.output_root) / "recommended_weights" /
            f"{self.client_id}_{network_context}.json"
        )

        if not context_weights_path.exists():
            self.logs.append({
                "action": "CONTEXT_RECOMMENDED_WEIGHTS_NOT_FOUND",
                "client_id": self.client_id,
                "network_context": network_context,
                "decision_count": self.decision_count,
                "path": str(context_weights_path)
            })
            return

        with context_weights_path.open("r", encoding="utf-8") as f:
            recommendation = json.load(f)

        self._apply_weight_overrides(
            recommendation,
            log_action="CONTEXT_RECOMMENDED_WEIGHTS_APPLIED",
            extra_log_fields={
                "network_context": network_context,
                "decision_count": self.decision_count
            }
        )

    
    OVERRIDABLE_WEIGHT_FIELDS = [
        "switch_cost_weight",
        "stall_weight",
        "energy_weight",
        "marginal_utility_threshold",
        "low_buffer_scale_factor",
        "medium_buffer_scale_factor",
        "high_buffer_scale_factor",
    ]

    def _apply_weight_overrides(
        self, recommendation, log_action, extra_log_fields=None
    ):
       

        applied_fields = {}

        for field_name in self.OVERRIDABLE_WEIGHT_FIELDS:
            value = recommendation.get(field_name)

            if value is not None:
                setattr(self, field_name, value)
                applied_fields[field_name] = value

        reasoning_key = (
            extra_log_fields.get("network_context")
            if extra_log_fields and extra_log_fields.get("network_context")
            else "session_start"
        )
        self.applied_weight_reasoning[reasoning_key] = recommendation.get(
            "reasoning"
        )

        log_entry = {
            "action": log_action,
            "client_id": self.client_id,
            "applied_fields": applied_fields
        }
        if extra_log_fields:
            log_entry.update(extra_log_fields)

        self.logs.append(log_entry)

        return applied_fields

    def create_segment_request_event(
        self,
        event_time,
        segment_id,
        client_buffer_level
    ):
        """
        Create a segment request from the Virtual Client
        to its assigned Edge Server.

        The segment_id is supplied by the Simulation Controller
        or Event Queue.
        """

        # Reject an invalid segment ID.
        if segment_id < 1 or segment_id > self.total_segments:
            return None

        # Do not create another request when the buffer is full.
        if self.buffer_level >= self.max_buffer:
            return None

        # The Virtual Client uses its ABR logic to select the quality.
        selected_quality = self.select_bitrate(client_buffer_level)

        # The segment should arrive before the existing buffer is exhausted.
        deadline_time = event_time + self.buffer_level

        request_event = SegmentRequestEvent(
            event_time=event_time,
            requester_id=self.virtual_client_id,
            receiver_id=self.edge_server_id,
            video_name=self.video_name,
            segment_id=segment_id,
            segment_quality=selected_quality,
            deadline_time=deadline_time
        )

        self.logs.append({
            "action": "SEGMENT_REQUEST_CREATED",
            "event_time": event_time,
            "requester_id": self.virtual_client_id,
            "receiver_id": self.edge_server_id,
            "video_name": self.video_name,
            "segment_id": segment_id,
            "segment_quality": selected_quality,
            "deadline_time": deadline_time,
            "buffer_before_request_sec": self.buffer_level,
            "playback_position_before_request_sec":self.playback_position_sec,
            "stall_count_before_request": self.stall_count,
            "rebuffer_time_before_request_sec":self.total_rebuffer_time_sec,
            "is_stalling_before_request": self.is_stalling
        })

        return request_event
    def update_bandwidth_history(
            self,
            segment_size_kbits,
            download_time_sec
        ):
            """
            Calculate measured bandwidth from a completed segment download
            and store it for future ABR decisions.

            measured bandwidth (kbps) = segment size (kbits) / download time (sec)
            """

            if segment_size_kbits is None or segment_size_kbits <= 0:
                raise ValueError(
                    "segment_size_kbits must be greater than zero."
                )

            if download_time_sec is None or download_time_sec <= 0:
                raise ValueError(
                    "download_time_sec must be greater than zero."
                )

            measured_bandwidth_kbps = (
                segment_size_kbits / download_time_sec
            )

            self.last_measured_bandwidth_kbps = (
                measured_bandwidth_kbps
            )

            self.bandwidth_history.append(
                measured_bandwidth_kbps
            )

            self.logs.append({
                "action": "BANDWIDTH_MEASUREMENT_RECORDED",
                "segment_size_kbits": segment_size_kbits,
                "download_time_sec": download_time_sec,
                "measured_bandwidth_kbps": measured_bandwidth_kbps,
                "history_count": len(self.bandwidth_history)
            })

            return measured_bandwidth_kbps
    def calculate_throughput(self):
     

        average_previous_bandwidth = (
            self.get_average_previous_bandwidth(
                window_size=self.bandwidth_history_window
            )
        )

        if average_previous_bandwidth is None:
            self.logs.append({
                "action": "THROUGHPUT_ESTIMATION",
                "reason": "NO_PREVIOUS_BANDWIDTH",
                "average_previous_bandwidth_kbps": None,
                "safety_factor": self.safety_factor,
                "estimated_throughput_kbps": None
            })

            return None

        estimated_throughput = (
            average_previous_bandwidth
            * self.safety_factor
        )

        self.throughput_history.append(
            estimated_throughput
        )

        self.logs.append({
            "action": "THROUGHPUT_ESTIMATION",
            "reason": "RECENT_BANDWIDTH_AVERAGE",
            "average_previous_bandwidth_kbps":
                average_previous_bandwidth,
            "safety_factor": self.safety_factor,
            "estimated_throughput_kbps":
                estimated_throughput
        })

        return estimated_throughput
    #This will calculate the throughput

    def calculate_buffer_scaled_throughput(self, client_buffer_level):
       
    

        average_previous_bandwidth = (
            self.get_average_previous_bandwidth(
                window_size=self.bandwidth_history_window
            )
        )

        if average_previous_bandwidth is None:
            self.logs.append({
                "action": "BUFFER_SCALED_THROUGHPUT_ESTIMATION",
                "reason": "NO_PREVIOUS_BANDWIDTH",
                "average_previous_bandwidth_kbps": None,
                "client_buffer_level_sec": client_buffer_level,
                "scale_factor": None,
                "estimated_throughput_kbps": None
            })

            return None

        if client_buffer_level < self.low_buffer_threshold:
            scale_factor = self.low_buffer_scale_factor
            buffer_zone = "LOW"
        elif client_buffer_level < self.high_buffer_threshold:
            scale_factor = self.medium_buffer_scale_factor
            buffer_zone = "MEDIUM"
        else:
            scale_factor = self.high_buffer_scale_factor
            buffer_zone = "HIGH"

        estimated_throughput = (
            average_previous_bandwidth * scale_factor
        )

        self.logs.append({
            "action": "BUFFER_SCALED_THROUGHPUT_ESTIMATION",
            "reason": "RECENT_BANDWIDTH_AVERAGE",
            "average_previous_bandwidth_kbps":
                average_previous_bandwidth,
            "client_buffer_level_sec": client_buffer_level,
            "buffer_zone": buffer_zone,
            "scale_factor": scale_factor,
            "estimated_throughput_kbps": estimated_throughput
        })

        return estimated_throughput

    def get_average_previous_bandwidth(self, window_size=5):
        if not self.bandwidth_history:
            return None

        recent_bandwidths = self.bandwidth_history[-window_size:]
        average_bandwidth = sum(recent_bandwidths) / len(recent_bandwidths)

        return average_bandwidth
     
    def select_bitrate(self, client_buffer_level):
        """
        Select video bitrate using:
        1. Estimated throughput.
        2. The real client's current playback-buffer level.

        Args:
            client_buffer_level (float):
                Current playback-buffer level reported by the real
                client, in seconds.

        Returns:
            int:
                Selected bitrate in kbps.
        """
        print(
            "\n===== ABR ====="
        )

        print(
            "Buffer:",
            client_buffer_level
        )

        print(
            "Bandwidth history:",
            self.bandwidth_history
        )
        if not self.available_qualities:
            raise ValueError(
                "No available video qualities have been loaded."
            )

        if client_buffer_level < 0:
            raise ValueError(
                "Client buffer level cannot be negative."
            )

        # Ensure qualities are evaluated from lowest to highest.
        available_qualities = sorted(
            self.available_qualities
        )

        estimated_throughput = (
            self.calculate_throughput()
        )
        print("Estimated throughput:",estimated_throughput)

        # ---------------------------------------------
        # First segment: no bandwidth history
        # ---------------------------------------------
        if estimated_throughput is None:
            selected_bitrate = available_qualities[0]
            selection_reason = (
                "NO_BANDWIDTH_HISTORY_START_LOW"
            )

        else:
            # Find the highest quality that can be safely
            # supported by the estimated throughput.
            throughput_supported_bitrate = (
                available_qualities[0]
            )

            for bitrate in available_qualities:
                if bitrate <= estimated_throughput:
                    throughput_supported_bitrate = bitrate
                else:
                    break

            # ---------------------------------------------
            # Low client buffer
            # ---------------------------------------------
            if (
                client_buffer_level
                < self.low_buffer_threshold
            ):
                selected_bitrate = available_qualities[0]

                selection_reason = (
                    "LOW_BUFFER_SELECT_LOWEST_QUALITY"
                )

            # ---------------------------------------------
            # Medium client buffer
            # ---------------------------------------------
            elif (
                client_buffer_level
                < self.high_buffer_threshold
            ):
                selected_bitrate = (
                    throughput_supported_bitrate
                )

                selection_reason = (
                    "MEDIUM_BUFFER_THROUGHPUT_BASED"
                )

                # Avoid increasing by several quality levels
                # in one decision.
                if (
                    self.last_selected_bitrate_kbps
                    is not None
                    and selected_bitrate
                    > self.last_selected_bitrate_kbps
                    and self.last_selected_bitrate_kbps
                    in available_qualities
                ):
                    previous_index = (
                        available_qualities.index(
                            self.last_selected_bitrate_kbps
                        )
                    )

                    maximum_allowed_index = min(
                        previous_index + 1,
                        len(available_qualities) - 1
                    )

                    selected_bitrate = min(
                        selected_bitrate,
                        available_qualities[
                            maximum_allowed_index
                        ]
                    )

                    selection_reason = (
                        "MEDIUM_BUFFER_LIMIT_UPWARD_SWITCH"
                    )

            # ---------------------------------------------
            # High client buffer
            # ---------------------------------------------
            else:
                selected_bitrate = (
                    throughput_supported_bitrate
                )

                selection_reason = (
                    "HIGH_BUFFER_THROUGHPUT_BASED"
                )

        # ---------------------------------------------
        # Quality-switch tracking
        # ---------------------------------------------
        previous_quality = (
            self.last_selected_bitrate_kbps
        )

        quality_switched = False
        quality_change_kbps = 0
        switch_direction = "NONE"

        if previous_quality is not None:
            quality_change_kbps = (
                selected_bitrate - previous_quality
            )

            if selected_bitrate != previous_quality:
                quality_switched = True
                self.quality_switch_count += 1

                switch_magnitude = abs(
                    quality_change_kbps
                )

                self.quality_switch_magnitudes.append(
                    switch_magnitude
                )

                if selected_bitrate > previous_quality:
                    switch_direction = "UP"
                    self.upward_switch_count += 1

                else:
                    switch_direction = "DOWN"
                    self.downward_switch_count += 1

        self.last_selected_bitrate_kbps = (
            selected_bitrate
        )

        self.quality_history.append(selected_bitrate)

        # ---------------------------------------------
        # ABR decision log
        # ---------------------------------------------
        abr_log = {
            "action": "ABR_QUALITY_SELECTED",
            "reason": selection_reason,
            "previous_quality_kbps": previous_quality,
            "selected_quality_kbps": selected_bitrate,
            "quality_switched": quality_switched,
            "quality_change_kbps": quality_change_kbps,
            "switch_direction": switch_direction,
            "estimated_throughput_kbps":
                estimated_throughput,
            "client_buffer_level_sec":
                client_buffer_level,
            "low_buffer_threshold_sec":
                self.low_buffer_threshold,
            "high_buffer_threshold_sec":
                self.high_buffer_threshold,
            "quality_switch_count":
                self.quality_switch_count
        }

        self.logs.append(abr_log)
        self.abr_decision_logs.append(
            abr_log.copy()
        )
        print(
            "Selected bitrate:",
            selected_bitrate
        )
        return selected_bitrate

    def decide_quality(
        self,
        client_buffer_level,
        switch_cost_weight=None,
        stall_weight=None,
        energy_weight=None,
        marginal_utility_threshold=None,
        segment_id=None
    ):
        

        self.decision_count += 1

        # Computed before the weight variables are resolved below, on
        # purpose: this lets a context-triggered adaptation change
        # self.switch_cost_weight etc. in time for THIS decision to use
        # the new values, rather than lagging a decision behind.
        estimated_throughput = self.calculate_buffer_scaled_throughput(
            client_buffer_level
        )

        if segment_id is not None:
            self.context_by_segment_id[segment_id] = (
                classify_network_context(estimated_throughput)
            )

        self.maybe_adapt_weights_from_context(estimated_throughput)

        switch_cost_weight = (
            self.switch_cost_weight
            if switch_cost_weight is None else switch_cost_weight
        )
        stall_weight = (
            self.stall_weight
            if stall_weight is None else stall_weight
        )
        energy_weight = (
            self.energy_weight
            if energy_weight is None else energy_weight
        )
        marginal_utility_threshold = (
            self.marginal_utility_threshold
            if marginal_utility_threshold is None
            else marginal_utility_threshold
        )

        if segment_id is not None:
            self.weights_by_segment_id[segment_id] = {
                "switch_cost_weight": switch_cost_weight,
                "stall_weight": stall_weight,
                "energy_weight": energy_weight,
                "marginal_utility_threshold": marginal_utility_threshold,
                "low_buffer_scale_factor": self.low_buffer_scale_factor,
                "medium_buffer_scale_factor": (
                    self.medium_buffer_scale_factor
                ),
                "high_buffer_scale_factor": self.high_buffer_scale_factor,
            }

        if not self.available_qualities:
            raise ValueError(
                "No available video qualities have been loaded."
            )

        available_qualities = sorted(self.available_qualities)
        lowest_bitrate = available_qualities[0]
        highest_bitrate = available_qualities[-1]
        bitrate_range = highest_bitrate - lowest_bitrate

        previous_bitrate = (
            self.quality_history[-1]
            if self.quality_history
            else None
        )

        # First-ever decision: no history yet, same fallback
        # select_bitrate() uses.
        if previous_bitrate is None or estimated_throughput is None:
            chosen_bitrate = lowest_bitrate

            self.logs.append({
                "action": "UTILITY_QUALITY_SELECTED",
                "reason": "NO_HISTORY_START_LOW",
                "selected_quality_kbps": chosen_bitrate
            })

            self.quality_history.append(chosen_bitrate)

            # No history yet -- never a forced downgrade.
            if segment_id is not None:
                self.forced_downgrade_by_segment_id[segment_id] = False

            return chosen_bitrate

        def quality_utility(bitrate):
            if bitrate <= lowest_bitrate:
                return 0.0
            return math.log(bitrate / lowest_bitrate)

        def switch_cost(candidate, previous):
            if bitrate_range == 0:
                return 0.0
            return abs(candidate - previous) / bitrate_range

        def is_feasible(candidate):
            if estimated_throughput <= 0:
                return False
            estimated_download_time = (
                self.segment_duration * candidate
                / estimated_throughput
            )
            return estimated_download_time <= client_buffer_level

        baseline_utility = quality_utility(previous_bitrate)

     
        if not is_feasible(previous_bitrate):
            feasible_downgrades = [
                candidate for candidate in available_qualities
                if candidate < previous_bitrate and is_feasible(candidate)
            ]

            forced_bitrate = (
                max(feasible_downgrades)
                if feasible_downgrades
                else lowest_bitrate
            )

            self.forced_downgrade_count += 1

            self.logs.append({
                "action": "UTILITY_QUALITY_FORCED_DOWNGRADE",
                "reason": "PREVIOUS_QUALITY_NO_LONGER_FEASIBLE",
                "previous_quality_kbps": previous_bitrate,
                "selected_quality_kbps": forced_bitrate,
                "estimated_throughput_kbps": estimated_throughput,
                "client_buffer_level_sec": client_buffer_level
            })

            self.quality_history.append(forced_bitrate)

            if segment_id is not None:
                self.forced_downgrade_by_segment_id[segment_id] = True

            return forced_bitrate

        best_bitrate = previous_bitrate
        best_marginal_utility = 0.0

        for candidate in available_qualities:
            if candidate == previous_bitrate:
                continue

            stall_penalty = self.estimate_stall_penalty(
                candidate, client_buffer_level, estimated_throughput
            )
            energy_penalty = self.estimate_transcoding_energy_penalty(
                candidate, previous_bitrate, segment_id=segment_id
            )

            marginal_utility = (
                quality_utility(candidate)
                - baseline_utility
                - switch_cost_weight
                * switch_cost(candidate, previous_bitrate)
                - stall_weight * stall_penalty
                - energy_weight * energy_penalty
            )

            if (
                marginal_utility > marginal_utility_threshold
                and marginal_utility > best_marginal_utility
            ):
                best_bitrate = candidate
                best_marginal_utility = marginal_utility

        self.logs.append({
            "action": "UTILITY_QUALITY_SELECTED",
            "previous_quality_kbps": previous_bitrate,
            "selected_quality_kbps": best_bitrate,
            "changed": best_bitrate != previous_bitrate,
            "best_marginal_utility": best_marginal_utility,
            "estimated_throughput_kbps": estimated_throughput,
            "client_buffer_level_sec": client_buffer_level
        })

        self.quality_history.append(best_bitrate)

        if segment_id is not None:
            self.forced_downgrade_by_segment_id[segment_id] = False

        return best_bitrate

    def estimate_stall_penalty(
        self,
        candidate_bitrate,
        client_buffer_level,
        estimated_throughput
    ):
        

        if self.segment_duration is None:
            raise ValueError(
                "segment_duration has not been loaded yet."
            )

        if estimated_throughput is None or estimated_throughput <= 0:
            return None

        estimated_download_time = (
            self.segment_duration * candidate_bitrate
            / estimated_throughput
        )

        predicted_stall_seconds = max(
            0.0,
            estimated_download_time - client_buffer_level
        )

        self.logs.append({
            "action": "STALL_PENALTY_ESTIMATED",
            "candidate_bitrate_kbps": candidate_bitrate,
            "client_buffer_level_sec": client_buffer_level,
            "estimated_throughput_kbps": estimated_throughput,
            "estimated_download_time_sec": estimated_download_time,
            "predicted_stall_seconds": predicted_stall_seconds
        })

        return predicted_stall_seconds

    def compute_transcoding_energy_penalty(
        self,
        candidate_bitrate,
        previous_bitrate
    ):
        
        if candidate_bitrate == previous_bitrate:
            return 0.0

        available_qualities = sorted(self.available_qualities)
        candidate_tier = available_qualities.index(candidate_bitrate)
        previous_tier = available_qualities.index(previous_bitrate)
        tier_distance = abs(candidate_tier - previous_tier)

        if candidate_bitrate > previous_bitrate:
            slope = self.upscale_energy_slope_per_tier
        else:
            slope = self.downscale_energy_slope_per_tier

        return tier_distance * slope

    def estimate_transcoding_energy_penalty(
        self,
        candidate_bitrate,
        previous_bitrate,
        segment_id=None
    ):
        
        energy_penalty = self.compute_transcoding_energy_penalty(
            candidate_bitrate, previous_bitrate
        )

        self.logs.append({
            "action": "TRANSCODING_ENERGY_PENALTY_ESTIMATED",
            "segment_id": segment_id,
            "candidate_bitrate_kbps": candidate_bitrate,
            "previous_bitrate_kbps": previous_bitrate,
            "transcode_required": candidate_bitrate != previous_bitrate,
            "energy_penalty": energy_penalty
        })

        return energy_penalty

    def cache_segment(
        self,
        video_name,
        segment_id,
        segment_quality,
        segment_duration_sec,
        segment_size_kbits=None,
        file_name=None
    ):
        """
        Store a prefetched segment in the Virtual Client cache.

        Returns:
            bool:
                True if the segment was cached.
                False if it was already cached or the cache is full.
        """

        cache_key = (
            video_name,
            segment_id,
            segment_quality
        )

        # Do not store the same segment twice.
        if cache_key in self.cached_segments:
            self.logs.append({
                "action": "CACHE_INSERT_SKIPPED",
                "reason": "SEGMENT_ALREADY_CACHED",
                "video_name": video_name,
                "segment_id": segment_id,
                "segment_quality": segment_quality
            })

            return False

        # Do not exceed the maximum cache capacity.
        if len(self.cached_segments) >= self.max_cached_segments:
            self.logs.append({
                "action": "CACHE_INSERT_SKIPPED",
                "reason": "CACHE_FULL",
                "video_name": video_name,
                "segment_id": segment_id,
                "segment_quality": segment_quality,
                "cached_segment_count": len(
                    self.cached_segments
                ),
                "max_cached_segments":
                    self.max_cached_segments
            })

            return False

        self.cached_segments[cache_key] = {
            "video_name": video_name,
            "segment_id": segment_id,
            "segment_quality": segment_quality,
            "segment_duration_sec": segment_duration_sec,
            "segment_size_kbits": segment_size_kbits,
            "file_name": file_name
        }

        self.logs.append({
            "action": "SEGMENT_CACHED",
            "video_name": video_name,
            "segment_id": segment_id,
            "segment_quality": segment_quality,
            "segment_duration_sec": segment_duration_sec,
            "segment_size_kbits": segment_size_kbits,
            "cached_segment_count": len(
                self.cached_segments
            ),
            "max_cached_segments":
                self.max_cached_segments
        })

        return True
    
    def has_cached_segment(
        self,
        video_name,
        segment_id,
        segment_quality
    ):
        """
        Check whether a segment exists in the cache.
        """

        cache_key = (
            video_name,
            segment_id,
            segment_quality
        )

        return cache_key in self.cached_segments
    
    def get_cached_segment(
        self,
        video_name,
        segment_id,
        segment_quality,
        mark_used=False
    ):
        

        cache_key = (
            video_name,
            segment_id,
            segment_quality
        )

        cached_segment = self.cached_segments.get(
            cache_key
        )

        if cached_segment is None:
            self.logs.append({
                "action": "CACHE_MISS",
                "video_name": video_name,
                "segment_id": segment_id,
                "segment_quality": segment_quality
            })

            return None

        self.logs.append({
            "action": "CACHE_HIT",
            "video_name": video_name,
            "segment_id": segment_id,
            "segment_quality": segment_quality
        })

        if mark_used:
            cached_segment["used"] = True

        return cached_segment.copy()
    
    def remove_cached_segment(
            
        self,
        video_name,
        segment_id,
        segment_quality
    ):
        """
        Remove a segment from the cache.

        Returns:
            bool:
                True if the segment was removed.
                False if it did not exist.
        """

        cache_key = (
            video_name,
            segment_id,
            segment_quality
        )

        removed_segment = self.cached_segments.pop(
            cache_key,
            None
        )

        if removed_segment is None:
            self.logs.append({
                "action": "CACHE_REMOVE_SKIPPED",
                "reason": "SEGMENT_NOT_FOUND",
                "video_name": video_name,
                "segment_id": segment_id,
                "segment_quality": segment_quality
            })

            return False

        self.logs.append({
            "action": "SEGMENT_REMOVED_FROM_CACHE",
            "video_name": video_name,
            "segment_id": segment_id,
            "segment_quality": segment_quality,
            "cached_segment_count": len(
                self.cached_segments
            )
        })

        return True
    
    def create_prefetch_requests(
        self,
        event_time,
        current_segment_id,
        client_buffer_level,
        prefetch_count=None
    ):
        

        if prefetch_count is None:
            prefetch_count = self.prefetch_lookahead_count

        if prefetch_count < 1:
            raise ValueError(
                "prefetch_count must be at least 1."
            )

        prefetch_requests = []

        for offset in range(1, prefetch_count + 1):

            future_segment_id = (
                current_segment_id + offset
            )

            # Do not request beyond the final video segment.
            if future_segment_id > self.total_segments:
                break

            # Stop when the cache has reached capacity.
            if (
                len(self.cached_segments)
                >= self.max_cached_segments
            ):
                self.logs.append({
                    "action": "PREFETCH_STOPPED",
                    "reason": "CACHE_FULL",
                    "current_segment_id":
                        current_segment_id,
                    "future_segment_id":
                        future_segment_id,
                    "cached_segment_count":
                        len(self.cached_segments),
                    "max_cached_segments":
                        self.max_cached_segments
                })

                self.cache_full_stop_count += 1

                break

            # Quality isn't decided yet at this point, so dedupe by
            # segment_id alone: skip if this segment is already cached
            # under any quality.
            already_cached = any(
                cached_segment["segment_id"] == future_segment_id
                for cached_segment in self.cached_segments.values()
            )

            if already_cached:
                self.logs.append({
                    "action": "PREFETCH_REQUEST_SKIPPED",
                    "reason": "SEGMENT_ALREADY_CACHED",
                    "video_name": self.video_name,
                    "segment_id": future_segment_id
                })

                continue

            request_id = (
                f"{self.client_id}_PREFETCH_"
                f"{self.request_counter:05d}"
            )
            self.request_counter += 1

            request_event = PrefetchRequestEvent(
                event_time=event_time,
                requester_id=self.virtual_client_id,
                receiver_id=self.edge_server_id,
                request_id=request_id,
                video_name=self.video_name,
                segment_id=future_segment_id,
                client_id=self.client_id,
                client_buffer_level=client_buffer_level
            )

            prefetch_requests.append(
                request_event
            )

            self.prefetch_requests_issued += 1

            self.logs.append({
                "action": "PREFETCH_REQUEST_CREATED",
                "event_time": event_time,
                "request_id": request_id,
                "requester_id":
                    self.virtual_client_id,
                "receiver_id":
                    self.edge_server_id,
                "video_name": self.video_name,
                "current_segment_id":
                    current_segment_id,
                "prefetch_segment_id":
                    future_segment_id,
                "client_buffer_level_sec":
                    client_buffer_level
            })

        return prefetch_requests

    def handle_cache_store_event(self, event):
        """
        Process a CacheStoreEvent received from the EdgeServer.

        Flow:
        1. Validate sender and receiver.
        2. Store the segment in the VirtualClient cache.
        3. Log the operation.
        4. Return a CacheStoreResponseEvent.
        """

        # --------------------------------------------------
        # Validate receiver
        # --------------------------------------------------

        if event.receiver_id != self.virtual_client_id:
            raise ValueError(
                f"Receiver '{event.receiver_id}' does not match "
                f"VirtualClient '{self.virtual_client_id}'."
            )

        # --------------------------------------------------
        # Validate sender
        # --------------------------------------------------

        if event.requester_id != self.edge_server_id:
            raise ValueError(
                f"Requester '{event.requester_id}' does not match "
                f"EdgeServer '{self.edge_server_id}'."
            )

        # --------------------------------------------------
        # Create cache key
        # --------------------------------------------------

        cache_key = (
            event.video_name,
            event.segment_id,
            event.segment_quality
        )

        # --------------------------------------------------
        # Store segment
        # --------------------------------------------------

        self.cached_segments[cache_key] = {
            "video_name": event.video_name,
            "segment_id": event.segment_id,
            "segment_quality": event.segment_quality,
            "segment_size_kbits": event.segment_size_kbits,
            "segment_duration_sec": event.segment_duration_sec,
            "file_name": event.file_name,
            "download_time_sec": event.download_time_sec,
            "file_received_time": event.file_received_time,

            # Quality Control shared-memory metrics: was this segment
            # fetched speculatively (prefetch) or for a live request,
            # and has it actually been served to the real client yet.
            "is_prefetch": event.is_prefetch,
            "used": False
        }

        # --------------------------------------------------
        # Calculate cache statistics
        # --------------------------------------------------

        current_cache_entries = len(self.cached_segments)

        current_cache_size = sum(
            segment["segment_size_kbits"]
            for segment in self.cached_segments.values()
        )

        # --------------------------------------------------
        # Log the operation
        # --------------------------------------------------

        self.logs.append({
            "action": "CACHE_STORE_COMPLETED",
            "request_id": event.request_id,
            "video_name": event.video_name,
            "segment_id": event.segment_id,
            "segment_quality": event.segment_quality,
            "cache_entries": current_cache_entries,
            "cache_size_kbits": current_cache_size
        })

        # --------------------------------------------------
        # Return response event
        # --------------------------------------------------

        return CacheStoreResponseEvent(
            request_id=event.request_id,
            event_time=event.event_time,
            requester_id=self.virtual_client_id,
            receiver_id=self.edge_server_id,
            video_name=event.video_name,
            segment_id=event.segment_id,
            segment_quality=event.segment_quality,
            cache_store_success=True,
            current_cache_size=current_cache_size,
            current_cache_entries=current_cache_entries
        )
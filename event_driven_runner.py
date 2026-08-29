
import argparse
import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

from src.client import Client
from src.constants import AGENTS_OUTPUT, QUALITY_TO_BITRATE
from src.edge_server import EdgeServer
from src.event_loop import EventLoop
from src.event_queue import EventQueue
from src.network_model import NetworkModel
from src.remote_server import RemoteServer
from src.virtual_client import VirtualClient

from simulation_runner import SegmentResult, SimulationRunner


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------


@dataclass
class ClientConfig:
    client_id: str
    video_name: str
    bandwidth_file: str
    client_port: int
    virtual_client_id: str
    virtual_client_port: int
    bandwidth_dataset_label: str = ""


@dataclass
class MultiClientConfig:
    video_folder: str = "dataset/final_test/segments"
    output_root: str = AGENTS_OUTPUT

    run_folder_subdir: str = ""

    edge_server_id: str = "edge_server_1"
    edge_server_ip: str = "127.0.0.1"
    edge_server_port: int = 8000

    remote_server_id: str = "remote_server_1"
    remote_server_ip: str = "127.0.0.1"
    remote_server_port: int = 9000

    start_time_sec: float = 0.0
    debug: bool = True

   
    apply_recommended_weights: bool = False

    live_llm_adaptation: bool = False


    run_type: str = "unlabeled"

    clients: List[ClientConfig] = field(default_factory=lambda: [
        ClientConfig(
            client_id="client_1",
            video_name="video_1_v2",
            bandwidth_file="dataset/bandwidth/sample1.csv",
            client_port=6000,
            virtual_client_id="virtual_client_1",
            virtual_client_port=7000,
        ),
        ClientConfig(
            client_id="client_2",
            video_name="video_2_v2",
            bandwidth_file="dataset/bandwidth/sample2.csv",
            client_port=6001,
            virtual_client_id="virtual_client_2",
            virtual_client_port=7001,
        ),
        ClientConfig(
            client_id="client_3",
            video_name="video_3_v2",
            bandwidth_file="dataset/bandwidth/sample3.csv",
            client_port=6002,
            virtual_client_id="virtual_client_3",
            virtual_client_port=7002,
        ),
    ])


# ---------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------


class MultiClientEventDrivenRunner:
    """Orchestrates a multi-client video simulation via EventLoop."""

    def __init__(self, config: MultiClientConfig):
        self.config = config

        self.remote_server: Optional[RemoteServer] = None
        self.edge_server: Optional[EdgeServer] = None

        # Keyed by client_id.
        self.network_models: Dict[str, NetworkModel] = {}
        self.virtual_clients: Dict[str, VirtualClient] = {}
        self.clients: Dict[str, Client] = {}

        self.event_queue: Optional[EventQueue] = None
        self.event_loop: Optional[EventLoop] = None

        # Keyed by client_id.
        self.segment_results: Dict[str, List[SegmentResult]] = {}

    # -----------------------------------------------------------------
    # Setup
    # -----------------------------------------------------------------

    @staticmethod
    def build_weight_advisor_trigger():
       

        from src.agentic.main import run_weight_advisor

        def trigger(client_id: str, network_context: str) -> None:
            run_weight_advisor(client_id)

        return trigger

    def build_components(self) -> None:
        """Create, register and wire every client and shared component."""

        if not self.config.clients:
            raise ValueError("MultiClientConfig.clients cannot be empty.")

        # Build every client's own NetworkModel first, so the first one
        # can be used as RemoteServer's required fallback model.
        for client_config in self.config.clients:
            network_model = NetworkModel()
            network_model.load_bandwidth_trace(client_config.bandwidth_file)
            self.network_models[client_config.client_id] = network_model

        first_client_id = self.config.clients[0].client_id

        self.remote_server = RemoteServer(
            server_id=self.config.remote_server_id,
            ip_address=self.config.remote_server_ip,
            port=self.config.remote_server_port,
            network_model=self.network_models[first_client_id],
        )

        self.edge_server = EdgeServer(
            edge_server_id=self.config.edge_server_id,
            ip_address=self.config.edge_server_ip,
            port=self.config.edge_server_port,
        )

        self.remote_server.load_segments_from_file(self.config.video_folder)
        self.remote_server.register_edge_server(self.edge_server)

        # Register every client's network model explicitly (including
        # the first one, so the mapping doesn't rely on the constructor
        # fallback coincidence above).
        for client_id, network_model in self.network_models.items():
            self.remote_server.register_network_model(
                client_id, network_model
            )

        self.event_queue = EventQueue()
        self.event_loop = EventLoop(
            event_queue=self.event_queue,
            debug=self.config.debug,
        )

        self.event_loop.register_component(
            self.remote_server.server_id, self.remote_server
        )
        self.event_loop.register_component(
            self.edge_server.edge_server_id, self.edge_server
        )

        weight_advisor_trigger = (
            self.build_weight_advisor_trigger()
            if self.config.live_llm_adaptation
            else None
        )

        for client_config in self.config.clients:

            if client_config.video_name not in self.remote_server.video_segments:
                available = sorted(self.remote_server.video_segments.keys())
                raise ValueError(
                    f"Video '{client_config.video_name}' "
                    f"(requested by {client_config.client_id}) was not "
                    f"loaded. Available videos: {available}"
                )

            virtual_client = VirtualClient(
                virtual_client_id=client_config.virtual_client_id,
                client_id=client_config.client_id,
                edge_server_id=self.config.edge_server_id,
                ip_address=self.config.edge_server_ip,
                port=client_config.virtual_client_port,
                apply_recommended_weights=(
                    self.config.apply_recommended_weights
                ),
                weight_advisor_trigger=weight_advisor_trigger,
                output_root=self.config.output_root,
            )
            self.edge_server.register_virtual_client(virtual_client)
            self.virtual_clients[client_config.client_id] = virtual_client

            client = Client(
                client_id=client_config.client_id,
                ip_address="127.0.0.1",
                port=client_config.client_port,
            )

            client.video_name = client_config.video_name
            client.autonomous_mode = True
            self.clients[client_config.client_id] = client

            self.event_loop.register_component(
                virtual_client.virtual_client_id, virtual_client
            )
            self.event_loop.register_real_client(client.client_id, client)

        if self.config.debug:
            self.print_setup_summary()

    def print_setup_summary(self) -> None:
        print()
        print("=" * 60)
        print("PHASE 2 MULTI-CLIENT EVENT-DRIVEN SIMULATION SETUP")
        print("=" * 60)
        for client_config in self.config.clients:
            trace = self.network_models[client_config.client_id]
            print(
                f"{client_config.client_id}: video={client_config.video_name} "
                f"bandwidth_file={client_config.bandwidth_file} "
                f"samples={len(trace.bandwidth_trace)}"
            )
        print("Mode: fully event-driven (Connection -> MPD -> Segments)")
        print("=" * 60)

    # -----------------------------------------------------------------
    # Run
    # -----------------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        """Run every client's simulation together, in one shared EventLoop."""

        if self.event_loop is None:
            self.build_components()

        for client in self.clients.values():
            connection_request = client.create_connection_request_event(
                event_time=self.config.start_time_sec,
                edge_server_id=self.config.edge_server_id,
            )
            self.event_loop.schedule_event(connection_request)

        loop_summary = self.event_loop.run()

        for client_id, client in self.clients.items():
            self.segment_results[client_id] = self.build_segment_results(
                client_id, client
            )

        run_folder = self.make_run_folder()
        combined_summary = self.build_combined_summary(loop_summary)

        self.export_combined_csv(run_folder)
        self.export_combined_summary(run_folder, combined_summary)
        self.export_shared_memory_records(combined_summary)
        self.export_quality_control_shared_memory_records(combined_summary)
        self.export_segment_shared_memory_records(combined_summary)
        self.export_run_registry_entry(combined_summary)
        self.print_summary(combined_summary)

        return combined_summary

    # -----------------------------------------------------------------
    # Metrics reconstruction from Client.logs (per client)
    # -----------------------------------------------------------------

    def build_segment_results(
        self, client_id: str, client: Client
    ) -> List[SegmentResult]:
       

        requests_by_id: Dict[Any, Dict[str, Any]] = {}
        for log in client.logs:
            if log.get("action") == "SEGMENT_REQUEST_CREATED":
                requests_by_id[log["request_id"]] = log

        results: List[SegmentResult] = []

        for log in client.logs:

            if log.get("action") != "SEGMENT_RECEIVED_HANDLED":
                continue

            request_id = log.get("request_id")
            request_log = requests_by_id.get(request_id)

            if request_log is None:
                continue

            request_time = float(request_log["event_time"])
            received_time = float(log["event_time"])
            cache_status = log.get("cache_status")
            download_time = float(log["download_time_sec"])
            segment_size = float(log["file_size_kbits"])

            measured_throughput = None
            if download_time > 0:
                measured_throughput = segment_size / download_time

            bandwidth = log.get("bandwidth_kbps") if cache_status == "CACHE_MISS" else None

            deadline = log.get("deadline_time")
            deadline_time = float(deadline) if deadline is not None else 0.0
            deadline_missed = (
                deadline is not None and received_time > float(deadline)
            )

            results.append(
                SegmentResult(
                    request_id=request_id,
                    segment_id=int(log["segment_id"]),
                    request_time_sec=request_time,
                    received_time_sec=received_time,
                    cache_status=str(cache_status),
                    selected_quality=log["bitrate_kbps"],
                    segment_size_kbits=segment_size,
                    segment_duration_sec=float(log["segment_duration_sec"]),
                    bandwidth_kbps=bandwidth,
                    download_time_sec=download_time,
                    measured_throughput_kbps=measured_throughput,
                    buffer_before_sec=float(
                        request_log["buffer_before_request_sec"]
                    ),
                    buffer_after_sec=float(
                        log["buffer_after_download_sec"]
                    ),
                    playback_position_before_sec=float(
                        request_log["playback_position_before_request_sec"]
                    ),
                    playback_position_after_sec=float(
                        log["playback_position_after_download_sec"]
                    ),
                    deadline_time_sec=deadline_time,
                    deadline_missed=bool(deadline_missed),
                    playback_started=bool(log["playback_started"]),
                    stall_count=int(log["stall_count_after_download"]),
                    total_rebuffer_time_sec=float(
                        log["rebuffer_time_after_download_sec"]
                    ),
                )
            )

        results.sort(key=lambda row: row.segment_id)
        return results

    # -----------------------------------------------------------------
    # Per-client summary + combined summary
    # -----------------------------------------------------------------

    def build_client_summary(self, client_id: str) -> Dict[str, Any]:
        results = self.segment_results[client_id]

        if not results:
            raise RuntimeError(
                f"No completed segments recorded for '{client_id}'. "
                "Check the debug output above for where its pipeline "
                "stalled."
            )

        client = self.clients[client_id]
        virtual_client = self.virtual_clients[client_id]

        cache_hits = sum(row.cache_status == "CACHE_HIT" for row in results)
        cache_misses = sum(row.cache_status == "CACHE_MISS" for row in results)

        throughputs = [
            row.measured_throughput_kbps
            for row in results
            if row.measured_throughput_kbps is not None
        ]

        quality_values = [
            SimulationRunner.quality_to_number(row.selected_quality)
            for row in results
        ]
        quality_values = [v for v in quality_values if v is not None]

  
        quality_switch_count = 0
        upward_switch_count = 0
        downward_switch_count = 0
        previous_bitrate_for_switch_count = None
        for row in results:
            current_bitrate = QUALITY_TO_BITRATE[row.selected_quality]
            if (
                previous_bitrate_for_switch_count is not None
                and current_bitrate != previous_bitrate_for_switch_count
            ):
                quality_switch_count += 1
                if current_bitrate > previous_bitrate_for_switch_count:
                    upward_switch_count += 1
                else:
                    downward_switch_count += 1
            previous_bitrate_for_switch_count = current_bitrate

      
        forced_downgrade_count = sum(
            1
            for row in results
            if virtual_client.forced_downgrade_by_segment_id.get(
                row.segment_id, False
            )
        )

        total_segments = len(results)

        first_playback_log = next(
            (
                log
                for log in client.logs
                if log.get("action") == "PLAYBACK_STARTED"
            ),
            None,
        )

        startup_delay = None
        if first_playback_log is not None:
            startup_delay = (
                float(first_playback_log["event_time"])
                - self.config.start_time_sec
            )

        pending_for_client = sum(
            1
            for request in self.edge_server.pending_requests.values()
            if request.get("client_id") == client_id
        )

        return {
            "video_name": client.video_name,
            "total_segments": total_segments,
            "client_completion_time_sec": max(
                row.received_time_sec for row in results
            ),
            "startup_delay_sec": startup_delay,
            "final_buffer_level_sec": float(
                getattr(client, "buffer_level", 0)
            ),
            "playback_position_sec": float(
                getattr(client, "playback_position_sec", 0)
            ),
            "playback_started": bool(
                getattr(client, "playback_started", False)
            ),
            "stall_count": int(getattr(client, "stall_count", 0)),
            "total_rebuffer_time_sec": float(
                getattr(client, "total_rebuffer_time_sec", 0)
            ),
            "deadline_miss_count": sum(
                row.deadline_missed for row in results
            ),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_hit_ratio": cache_hits / total_segments,
            "cache_miss_ratio": cache_misses / total_segments,
            "average_download_time_sec": mean(
                row.download_time_sec for row in results
            ),
            "average_measured_throughput_kbps": (
                mean(throughputs) if throughputs else None
            ),
            "average_selected_quality": (
                mean(quality_values) if quality_values else None
            ),
            "quality_switch_count": quality_switch_count,
            "upward_switch_count": upward_switch_count,
            "downward_switch_count": downward_switch_count,
            "forced_downgrade_count": forced_downgrade_count,
            "cached_segment_count": len(virtual_client.cached_segments),
            "pending_request_count": pending_for_client,
        }

    def build_combined_summary(
        self, loop_summary: Dict[str, Any]
    ) -> Dict[str, Any]:
        return {
            "run_started_at": self.run_started_at,
            "client_count": len(self.clients),
            "overall_simulation_completion_time_sec":
                loop_summary["final_simulation_time_sec"],
            "overall_events_processed":
                loop_summary["processed_event_count"],
            "clients": {
                client_id: self.build_client_summary(client_id)
                for client_id in self.clients
            },
        }

    # -----------------------------------------------------------------
    # Output: one combined CSV + one combined summary, per run folder
    # -----------------------------------------------------------------

    def make_run_folder(self) -> Path:
        self.run_started_at = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = Path(self.config.output_root)
        if self.config.run_folder_subdir:
            base = base / self.config.run_folder_subdir
        run_folder = base / f"run_{self.run_started_at}"
        run_folder.mkdir(parents=True, exist_ok=True)
        return run_folder

    def export_combined_csv(self, run_folder: Path) -> None:
        csv_path = run_folder / "event_driven_simulation_results.csv"

        rows: List[Dict[str, Any]] = []
        for client_id, results in self.segment_results.items():
            video_name = self.clients[client_id].video_name
            for result in results:
                row = {"client_id": client_id, "video_name": video_name}
                row.update(asdict(result))
                rows.append(row)

        rows.sort(key=lambda row: (row["client_id"], row["segment_id"]))

        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        if self.config.debug:
            print(f"\nCombined segment CSV written to: {csv_path}")

    def export_combined_summary(
        self, run_folder: Path, combined_summary: Dict[str, Any]
    ) -> None:
        summary_path = run_folder / "event_driven_simulation_results_summary.json"

        with summary_path.open("w", encoding="utf-8") as json_file:
            json.dump(combined_summary, json_file, indent=2)

        if self.config.debug:
            print(f"Combined summary JSON written to: {summary_path}")

    def export_shared_memory_records(
        self, combined_summary: Dict[str, Any]
    ) -> None:
    

        shared_memory_dir = Path(self.config.output_root) / "shared_memory"
        shared_memory_dir.mkdir(parents=True, exist_ok=True)
        shared_memory_path = (
            shared_memory_dir / "traffic_optimization_sessions.jsonl"
        )

        session_id = combined_summary["run_started_at"]

        with shared_memory_path.open("a", encoding="utf-8") as f:
            for client_id, client_summary in (
                combined_summary["clients"].items()
            ):
                virtual_client = self.virtual_clients[client_id]

                record = {
                    "client_id": client_id,
                    "session_id": session_id,
                    "run_type": self.config.run_type,
                    "switch_cost_weight": virtual_client.switch_cost_weight,
                    "stall_weight": virtual_client.stall_weight,
                    "energy_weight": virtual_client.energy_weight,
                    "marginal_utility_threshold": (
                        virtual_client.marginal_utility_threshold
                    ),
                    "low_buffer_scale_factor": (
                        virtual_client.low_buffer_scale_factor
                    ),
                    "medium_buffer_scale_factor": (
                        virtual_client.medium_buffer_scale_factor
                    ),
                    "high_buffer_scale_factor": (
                        virtual_client.high_buffer_scale_factor
                    ),
                    "stall_count": client_summary["stall_count"],
                    "total_rebuffer_time_sec": (
                        client_summary["total_rebuffer_time_sec"]
                    ),
                    "quality_switch_count": (
                        client_summary["quality_switch_count"]
                    ),
                    "upward_switch_count": (
                        client_summary["upward_switch_count"]
                    ),
                    "downward_switch_count": (
                        client_summary["downward_switch_count"]
                    ),
                    "average_selected_quality": (
                        client_summary["average_selected_quality"]
                    ),
                    "deadline_miss_count": (
                        client_summary["deadline_miss_count"]
                    ),
                    "forced_downgrade_count": (
                        client_summary["forced_downgrade_count"]
                    ),
                    "average_measured_throughput_kbps": (
                        client_summary["average_measured_throughput_kbps"]
                    ),
                }

                f.write(json.dumps(record) + "\n")

        if self.config.debug:
            print(
                f"Shared-memory session records appended to: "
                f"{shared_memory_path}"
            )

    def export_quality_control_shared_memory_records(
        self, combined_summary: Dict[str, Any]
    ) -> None:
  

        shared_memory_dir = Path(self.config.output_root) / "shared_memory"
        shared_memory_dir.mkdir(parents=True, exist_ok=True)
        shared_memory_path = (
            shared_memory_dir / "quality_control_sessions.jsonl"
        )

        session_id = combined_summary["run_started_at"]

        with shared_memory_path.open("a", encoding="utf-8") as f:
            for client_id, client_summary in (
                combined_summary["clients"].items()
            ):
                virtual_client = self.virtual_clients[client_id]

                record = {
                    "client_id": client_id,
                    "session_id": session_id,
                    "run_type": self.config.run_type,
                    "max_cached_segments": (
                        virtual_client.max_cached_segments
                    ),
                    "cache_hits": client_summary["cache_hits"],
                    "cache_misses": client_summary["cache_misses"],
                    "cache_hit_ratio": client_summary["cache_hit_ratio"],
                    "prefetch_requests_issued": (
                        virtual_client.prefetch_requests_issued
                    ),
                    "cache_full_stop_count": (
                        virtual_client.cache_full_stop_count
                    ),
                   
                }

                f.write(json.dumps(record) + "\n")

        if self.config.debug:
            print(
                f"Quality Control shared-memory records appended to: "
                f"{shared_memory_path}"
            )

   
    QOE_LAMBDA = 1.0
    QOE_MU_S = 3000.0

    def export_segment_shared_memory_records(
        self, combined_summary: Dict[str, Any]
    ) -> None:
       
        
        shared_memory_dir = Path(self.config.output_root) / "shared_memory"
        shared_memory_dir.mkdir(parents=True, exist_ok=True)
        shared_memory_path = shared_memory_dir / "segment_decisions.jsonl"

        session_id = combined_summary["run_started_at"]

       
        self.segment_totals_by_client: Dict[str, Dict[str, float]] = {}

        with shared_memory_path.open("a", encoding="utf-8") as f:
            for client_id, results in self.segment_results.items():
                virtual_client = self.virtual_clients[client_id]

                client_totals = self.segment_totals_by_client.setdefault(
                    client_id,
                    {"total_qoe": 0.0, "total_energy_penalty": 0.0}
                )

                previous_bitrate_kbps = None
                previous_cumulative_rebuffer = 0.0

                for row in results:
                    
                    current_bitrate_kbps = QUALITY_TO_BITRATE[
                        row.selected_quality
                    ]

                    
                    network_context = virtual_client.context_by_segment_id.get(
                        row.segment_id
                    )

                    weight_snapshot = (
                        virtual_client.weights_by_segment_id.get(
                            row.segment_id, {}
                        )
                    )

                    if previous_bitrate_kbps is None:
                        energy_penalty = 0.0
                        switching_penalty = 0.0
                    else:
                        energy_penalty = (
                            virtual_client
                            .compute_transcoding_energy_penalty(
                                current_bitrate_kbps, previous_bitrate_kbps
                            )
                        )
                        switching_penalty = abs(
                            current_bitrate_kbps - previous_bitrate_kbps
                        )

                    stall_duration_this_segment = max(
                        0.0,
                        row.total_rebuffer_time_sec
                        - previous_cumulative_rebuffer
                    )

                    qoe_contribution = (
                        self.QOE_LAMBDA * current_bitrate_kbps
                        - self.QOE_LAMBDA * switching_penalty
                        - self.QOE_MU_S * stall_duration_this_segment
                    )

                    record = {
                        "client_id": client_id,
                        "session_id": session_id,
                        "run_type": self.config.run_type,
                        "segment_id": row.segment_id,
                        # Observation
                        "cache_status": row.cache_status,
                        "measured_throughput_kbps": (
                            row.measured_throughput_kbps
                        ),
                        "bandwidth_kbps": row.bandwidth_kbps,
                        "buffer_before_sec": row.buffer_before_sec,
                        "buffer_after_sec": row.buffer_after_sec,
                        "playback_position_before_sec": (
                            row.playback_position_before_sec
                        ),
                        "network_context": network_context,
                        # Action
                        "selected_quality": row.selected_quality,
                        "selected_bitrate_kbps": current_bitrate_kbps,
                        "switch_cost_weight": (
                            weight_snapshot.get("switch_cost_weight")
                        ),
                        "stall_weight": weight_snapshot.get("stall_weight"),
                        "energy_weight": weight_snapshot.get("energy_weight"),
                        "marginal_utility_threshold": (
                            weight_snapshot.get("marginal_utility_threshold")
                        ),
                        "low_buffer_scale_factor": (
                            weight_snapshot.get("low_buffer_scale_factor")
                        ),
                        "medium_buffer_scale_factor": (
                            weight_snapshot.get("medium_buffer_scale_factor")
                        ),
                        "high_buffer_scale_factor": (
                            weight_snapshot.get("high_buffer_scale_factor")
                        ),
                        # Outcome
                        "deadline_missed": row.deadline_missed,
                        "stall_count": row.stall_count,
                        "total_rebuffer_time_sec": (
                            row.total_rebuffer_time_sec
                        ),
                        "energy_penalty": energy_penalty,
                        "qoe_contribution": qoe_contribution,
                    }

                    f.write(json.dumps(record) + "\n")

                    client_totals["total_qoe"] += qoe_contribution
                    client_totals["total_energy_penalty"] += energy_penalty

                    previous_bitrate_kbps = current_bitrate_kbps
                    previous_cumulative_rebuffer = (
                        row.total_rebuffer_time_sec
                    )

        if self.config.debug:
            print(
                f"Per-segment shared-memory records appended to: "
                f"{shared_memory_path}"
            )

    def export_run_registry_entry(
        self, combined_summary: Dict[str, Any]
    ) -> None:
        
        registry_path = Path(self.config.output_root) / "run_registry.jsonl"
        registry_path.parent.mkdir(parents=True, exist_ok=True)

        session_id = combined_summary["run_started_at"]

        with registry_path.open("a", encoding="utf-8") as f:
            client_configs_by_id = {
                client_config.client_id: client_config
                for client_config in self.config.clients
            }

            for client_id, client_summary in combined_summary["clients"].items():
                virtual_client = self.virtual_clients[client_id]
                totals = self.segment_totals_by_client.get(
                    client_id, {"total_qoe": 0.0, "total_energy_penalty": 0.0}
                )
                client_config = client_configs_by_id.get(client_id)

                entry = {
                    "session_id": session_id,
                    "run_type": self.config.run_type,
                    "client_id": client_id,
                    "video_name": client_summary["video_name"],
                    "bandwidth_dataset": (
                        (
                            client_config.bandwidth_dataset_label
                            or client_config.bandwidth_file
                        )
                        if client_config is not None
                        else None
                    ),
                    "weights_applied": {
                        "switch_cost_weight": (
                            virtual_client.switch_cost_weight
                        ),
                        "stall_weight": virtual_client.stall_weight,
                        "energy_weight": virtual_client.energy_weight,
                        "marginal_utility_threshold": (
                            virtual_client.marginal_utility_threshold
                        ),
                        "low_buffer_scale_factor": (
                            virtual_client.low_buffer_scale_factor
                        ),
                        "medium_buffer_scale_factor": (
                            virtual_client.medium_buffer_scale_factor
                        ),
                        "high_buffer_scale_factor": (
                            virtual_client.high_buffer_scale_factor
                        ),
                    },
                    "reasoning": dict(virtual_client.applied_weight_reasoning),
                    "outcome": {
                        "total_qoe": totals["total_qoe"],
                        "total_energy_penalty": (
                            totals["total_energy_penalty"]
                        ),
                        "quality_switch_count": (
                            client_summary["quality_switch_count"]
                        ),
                        "stall_count": client_summary["stall_count"],
                        "total_rebuffer_time_sec": (
                            client_summary["total_rebuffer_time_sec"]
                        ),
                        "deadline_miss_count": (
                            client_summary["deadline_miss_count"]
                        ),
                        "average_selected_quality": (
                            client_summary["average_selected_quality"]
                        ),
                    },
                }

                f.write(json.dumps(entry) + "\n")

        if self.config.debug:
            print(f"Run registry entries appended to: {registry_path}")

    @staticmethod
    def print_summary(combined_summary: Dict[str, Any]) -> None:
        print()
        print("=" * 60)
        print("MULTI-CLIENT EVENT-DRIVEN SIMULATION SUMMARY")
        print("=" * 60)
        print(f"run_started_at: {combined_summary['run_started_at']}")
        print(f"client_count: {combined_summary['client_count']}")
        print(
            "overall_simulation_completion_time_sec: "
            f"{combined_summary['overall_simulation_completion_time_sec']:.4f}"
        )
        print(
            f"overall_events_processed: "
            f"{combined_summary['overall_events_processed']}"
        )

        for client_id, summary in combined_summary["clients"].items():
            print()
            print("-" * 60)
            print(client_id)
            print("-" * 60)
            for key, value in summary.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")

        print("=" * 60)


# ---------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Phase 2 adaptive bitrate simulation for multiple "
            "clients at once, fully through EventLoop."
        )
    )

    parser.add_argument(
        "--video-folder",
        default="dataset/final_test/segments",
        help="Folder containing *_segments.csv files.",
    )
    parser.add_argument(
        "--output-root",
        default=AGENTS_OUTPUT,
        help="Parent folder; a run_<timestamp> folder is created inside it.",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress debug output."
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = MultiClientConfig(
        video_folder=args.video_folder,
        output_root=args.output_root,
        debug=not args.quiet,
    )

    runner = MultiClientEventDrivenRunner(config)
    runner.run()


if __name__ == "__main__":
    main()

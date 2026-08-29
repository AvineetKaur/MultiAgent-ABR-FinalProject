"""
network_model.py

Purpose:
--------
The NetworkModel simulates the network between the RemoteServer and the
EdgeServer. It calculates how long it takes to transfer a video segment
based on the available bandwidth trace.

Responsibilities
----------------
1. Load a bandwidth trace.
2. Keep track of the current network bandwidth.
3. Calculate segment download time.
4. Return the file arrival time.
"""

import csv


class NetworkModel:

    def __init__(self):
        """
        Create a new network model.
        """

        # List of bandwidth samples (kbps)
        self.bandwidth_trace = []

        # Current sample index
        self.current_index = 0

        # Current bandwidth (kbps)
        self.current_bandwidth = 0

    # ---------------------------------------------------------
    # Load bandwidth trace
    # ---------------------------------------------------------

    def load_bandwidth_trace(self, csv_file_path):
        """
        Load a bandwidth trace.

        CSV format:

        time_sec,bandwidth_kbps
        0,3200
        1,2800
        2,2500
        """

        self.bandwidth_trace.clear()

        with open(csv_file_path, "r") as csv_file:

            reader = csv.DictReader(csv_file)

            for row in reader:

                self.bandwidth_trace.append({
                    "time_sec": float(row["time_sec"]),
                    "bandwidth_kbps": float(row["bandwidth_kbps"])
                })

        if len(self.bandwidth_trace) == 0:
            raise ValueError("Bandwidth trace is empty.")

        self.current_index = 0
        self.current_bandwidth = self.bandwidth_trace[0]["bandwidth_kbps"]

    # ---------------------------------------------------------
    # Get bandwidth
    # ---------------------------------------------------------

    def get_bandwidth(self, current_time):
        """
        Return the bandwidth available at the given simulation time.
        """

        while (
            self.current_index + 1 < len(self.bandwidth_trace)
            and
            current_time >=
            self.bandwidth_trace[self.current_index + 1]["time_sec"]
        ):

            self.current_index += 1

        self.current_bandwidth = (
            self.bandwidth_trace[self.current_index]["bandwidth_kbps"]
        )

        return self.current_bandwidth

    # ---------------------------------------------------------
    # Download calculation
    # ---------------------------------------------------------

    def find_next_positive_bandwidth_time(self, from_time):
        """
        Scan the bandwidth trace for the first sample at or after
        from_time whose bandwidth is greater than zero, and return its
        time_sec. If bandwidth never recovers before the trace ends,
        returns the trace's final timestamp (still zero) -- the caller
        is responsible for handling that case.
        """

        for sample in self.bandwidth_trace:
            if (
                sample["time_sec"] >= from_time
                and sample["bandwidth_kbps"] > 0
            ):
                return sample["time_sec"]

        return self.bandwidth_trace[-1]["time_sec"]

    def calculate_download_time(self,file_size_kbits,start_time):
        """
        Calculate how long a file takes to download on the basis of current bandwidth.
        Parameters
        ----------
        file_size_kbits : float
        start_time ( Simulation time when download begins): float   

        Returns
        -------
        dict
        """
        bandwidth = self.get_bandwidth(start_time)
        wait_time = 0.0

        if bandwidth <= 0:
            resume_time = self.find_next_positive_bandwidth_time(
                start_time
            )
            wait_time = resume_time - start_time
            bandwidth = self.get_bandwidth(resume_time)

            if bandwidth <= 0:
                positive_bandwidths = [
                    sample["bandwidth_kbps"]
                    for sample in self.bandwidth_trace
                    if sample["bandwidth_kbps"] > 0
                ]
                if not positive_bandwidths:
                    raise ValueError(
                        "Bandwidth trace never has a positive "
                        "bandwidth value -- cannot compute a download "
                        "time."
                    )
                bandwidth = min(positive_bandwidths)
        download_time = wait_time + file_size_kbits / bandwidth
        file_received_time = start_time + download_time
        measured_throughput = file_size_kbits / download_time

        return {
            "bandwidth_kbps": bandwidth,
            "download_time_sec": download_time,
            "file_received_time": file_received_time,
            "measured_throughput_kbps": measured_throughput
        }

    def calculate_download_time_variable_bandwidth(
        self,
        file_size_kbits,
        start_time
    ):
        

        remaining_kbits = file_size_kbits
        current_time = start_time
        first_bandwidth_used = None

        while remaining_kbits > 0:

            bandwidth = self.get_bandwidth(current_time)

            if bandwidth <= 0:
                # Dead zone: no bits move this second, just let time
                # pass and check again next second. Deliberately does
                # NOT set first_bandwidth_used here -- a dead zone
                # isn't a real "speed used," so it shouldn't be
                # reported as one.
                current_time += 1.0
                continue

            if first_bandwidth_used is None:
                first_bandwidth_used = bandwidth

            deliverable_this_second = bandwidth * 1.0

            if deliverable_this_second >= remaining_kbits:
                # Finishes partway through this second.
                time_needed = remaining_kbits / bandwidth
                current_time += time_needed
                remaining_kbits = 0
            else:
                # This whole second isn't enough on its own -- use it
                # fully and move on to the next second's bandwidth.
                remaining_kbits -= deliverable_this_second
                current_time += 1.0

        download_time = current_time - start_time

        file_received_time = current_time

        measured_throughput = file_size_kbits / download_time

        return {

            "bandwidth_kbps": first_bandwidth_used,

            "download_time_sec": download_time,

            "file_received_time": file_received_time,

            "measured_throughput_kbps": measured_throughput
        }

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------

    def reset(self):

        self.current_index = 0

        if len(self.bandwidth_trace) > 0:

            self.current_bandwidth = (
                self.bandwidth_trace[0]["bandwidth_kbps"]
            )

    # ---------------------------------------------------------
    # String representation
    # ---------------------------------------------------------

    def __str__(self):

        return (
            f"NetworkModel("
            f"current_bandwidth={self.current_bandwidth} kbps)"
        )
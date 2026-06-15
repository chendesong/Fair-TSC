"""Pedestrian-aware metrics for the 3x4/5x5 benchmark runs.

This module intentionally leaves ``evaluate.py`` untouched.  The new
benchmark launchers import this file when they need mode-separated travel
time and equal vehicle/pedestrian summary metrics.
"""

from __future__ import annotations

import os
from typing import Dict, Optional
import xml.etree.ElementTree as ET

import numpy as np

import config as C
from evaluate import (
    MetricsCollector,
    compute_deltas_from_rollout,
    evaluate_run,
    load_shared_ue_critic,
    make_tripinfo_sumo_cmd,
    merge_sumo_cmds,
)


def _sum_or_zero(values) -> float:
    return float(np.sum(values)) if values else 0.0


def _mean_or_zero(values) -> float:
    return float(np.mean(values)) if values else 0.0


def _parse_flow_count(attrs: Dict[str, str], horizon_s: float) -> float:
    begin = float(attrs.get("begin", 0.0) or 0.0)
    end = float(attrs.get("end", horizon_s) or horizon_s)
    duration = max(min(end, float(horizon_s)) - max(begin, 0.0), 0.0)
    if attrs.get("number") not in (None, ""):
        try:
            return float(attrs["number"])
        except ValueError:
            return 0.0
    for key in ("vehsPerHour", "personsPerHour", "perHour"):
        if attrs.get(key) not in (None, ""):
            try:
                return float(attrs[key]) * duration / 3600.0
            except ValueError:
                return 0.0
    if attrs.get("period") not in (None, ""):
        try:
            period = max(float(attrs["period"]), 1e-9)
            return duration / period
        except ValueError:
            return 0.0
    return 0.0


def _resolve_existing_repo_path(path: Optional[str]) -> str:
    if not path:
        return ""
    expanded = os.path.abspath(os.path.expanduser(str(path)))
    if os.path.exists(expanded):
        return expanded
    normalized = str(path).replace("\\", "/")
    for marker in ("/nets/", "/outputs/", "/fair-tsc/"):
        idx = normalized.find(marker)
        if idx >= 0:
            candidate = os.path.join(C.BASE_DIR, *normalized[idx + 1 :].split("/"))
            if os.path.exists(candidate):
                return candidate
    return expanded


def parse_tripinfo(path: str, horizon_s: float) -> Dict[str, float]:
    """Parse SUMO tripinfo/personinfo into vehicle, pedestrian, and equal metrics."""
    vehicle_durations = []
    vehicle_waiting_times = []
    vehicle_time_losses = []
    person_durations = []
    person_waiting_times = []
    person_time_losses = []

    if path and os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            for _event, elem in ET.iterparse(path, events=("end",)):
                if elem.tag == "tripinfo":
                    for key, store in (
                        ("duration", vehicle_durations),
                        ("waitingTime", vehicle_waiting_times),
                        ("timeLoss", vehicle_time_losses),
                    ):
                        try:
                            store.append(float(elem.attrib.get(key, "0")))
                        except (TypeError, ValueError):
                            store.append(0.0)
                    elem.clear()
                elif elem.tag == "personinfo":
                    for key, store in (
                        ("traveltime", person_durations),
                        ("waitingTime", person_waiting_times),
                        ("timeLoss", person_time_losses),
                    ):
                        try:
                            raw = elem.attrib.get("traveltime", elem.attrib.get("duration", "0")) if key == "traveltime" else elem.attrib.get(key, "0")
                            store.append(float(raw))
                        except (TypeError, ValueError):
                            store.append(0.0)
                    elem.clear()
        except ET.ParseError:
            pass

    completed_vehicles = len(vehicle_durations)
    completed_persons = len(person_durations)
    completed_all = completed_vehicles + completed_persons
    hours = max(float(horizon_s) / 3600.0, 1e-9)
    total_vehicle_travel = _sum_or_zero(vehicle_durations)
    total_person_travel = _sum_or_zero(person_durations)
    mean_vehicle_travel = _mean_or_zero(vehicle_durations)
    mean_person_travel = _mean_or_zero(person_durations)
    return {
        "completed_vehicles": int(completed_vehicles),
        "throughput_veh_per_hour": float(completed_vehicles / hours),
        "total_travel_time_s": total_vehicle_travel,
        "mean_travel_time_s": mean_vehicle_travel,
        "total_vehicle_waiting_time_s": _sum_or_zero(vehicle_waiting_times),
        "mean_vehicle_waiting_time_s": _mean_or_zero(vehicle_waiting_times),
        "total_time_loss_s": _sum_or_zero(vehicle_time_losses),
        "mean_time_loss_s": _mean_or_zero(vehicle_time_losses),
        "completed_persons": int(completed_persons),
        "throughput_persons_per_hour": float(completed_persons / hours),
        "total_pedestrian_travel_time_s": total_person_travel,
        "mean_pedestrian_travel_time_s": mean_person_travel,
        "total_pedestrian_waiting_time_s": _sum_or_zero(person_waiting_times),
        "mean_pedestrian_waiting_time_s": _mean_or_zero(person_waiting_times),
        "total_pedestrian_time_loss_s": _sum_or_zero(person_time_losses),
        "mean_pedestrian_time_loss_s": _mean_or_zero(person_time_losses),
        "completed_all_person_vehicle": int(completed_all),
        "total_all_travel_time_s": float(total_vehicle_travel + total_person_travel),
        "mean_all_travel_time_s": (
            float((total_vehicle_travel + total_person_travel) / completed_all) if completed_all else 0.0
        ),
        "total_travel_time_equal_weight_s": float(0.5 * total_vehicle_travel + 0.5 * total_person_travel),
        "mean_travel_time_equal_weight_s": float(0.5 * mean_vehicle_travel + 0.5 * mean_person_travel),
    }


def parse_route_demands(path: str, horizon_s: float) -> Dict[str, float]:
    """Estimate vehicle and pedestrian demand from route files."""
    path = _resolve_existing_repo_path(path)
    if not path or not os.path.exists(path):
        return {
            "total_vehicle_demand": 0.0,
            "total_pedestrian_demand": 0.0,
            "total_person_vehicle_demand": 0.0,
        }
    vehicle_total = 0.0
    pedestrian_total = 0.0
    for _event, elem in ET.iterparse(path, events=("end",)):
        tag = elem.tag
        if tag in {"vehicle", "trip"}:
            vehicle_total += 1.0
        elif tag == "person":
            pedestrian_total += 1.0
        elif tag == "flow":
            vehicle_total += _parse_flow_count(elem.attrib, horizon_s=horizon_s)
        elif tag == "personFlow":
            pedestrian_total += _parse_flow_count(elem.attrib, horizon_s=horizon_s)
        elem.clear()
    return {
        "total_vehicle_demand": float(vehicle_total),
        "total_pedestrian_demand": float(pedestrian_total),
        "total_person_vehicle_demand": float(vehicle_total + pedestrian_total),
    }


def attach_tripinfo_metrics(result: Dict, path: str, horizon_s: float) -> Dict:
    """Attach mode-separated tripinfo metrics without changing the old files."""
    trip = parse_tripinfo(path, horizon_s=horizon_s)
    route_file = result.get("route_file") or getattr(C, "ROUTE_FILE", "")
    demands = parse_route_demands(route_file, horizon_s=horizon_s)
    vehicle_demand = float(result.get("total_vehicle_demand", demands["total_vehicle_demand"]) or 0.0)
    pedestrian_demand = float(demands["total_pedestrian_demand"] or 0.0)
    vehicle_completion = (
        float(trip.get("completed_vehicles", 0.0) or 0.0) / vehicle_demand if vehicle_demand > 0.0 else 0.0
    )
    pedestrian_completion = (
        float(trip.get("completed_persons", 0.0) or 0.0) / pedestrian_demand if pedestrian_demand > 0.0 else 0.0
    )

    trip.update(
        {
            "total_vehicle_demand": vehicle_demand,
            "total_pedestrian_demand": pedestrian_demand,
            "total_person_vehicle_demand": float(vehicle_demand + pedestrian_demand),
            "unfinished_pedestrian_demand": (
                float(max(pedestrian_demand - float(trip.get("completed_persons", 0.0) or 0.0), 0.0))
                if pedestrian_demand
                else 0.0
            ),
            "completion_rate_vehicle_demand": vehicle_completion,
            "completion_rate_pedestrian_demand": pedestrian_completion,
            "completion_rate_equal_weight_demand": float(0.5 * vehicle_completion + 0.5 * pedestrian_completion),
        }
    )
    result.update(trip)
    result["tripinfo_xml"] = os.path.abspath(os.path.expanduser(path))

    vehicle_queue = float(result.get("vehicle_queue_mean", 0.0) or 0.0)
    pedestrian_queue = float(result.get("ped_queue_mean", 0.0) or 0.0)
    result["avg_queue_total_person_vehicle"] = float(vehicle_queue + pedestrian_queue)
    result["avg_queue_equal_weight"] = float(0.5 * vehicle_queue + 0.5 * pedestrian_queue)
    result["pedestrian_teleported_total"] = 0.0
    result["teleported_total_equal_weight"] = float(0.5 * float(result.get("teleported_total", 0.0) or 0.0))

    if trip.get("total_travel_time_equal_weight_s", 0.0) > 0.0:
        result["efficiency"] = -float(trip["total_travel_time_equal_weight_s"])
        result["efficiency_metric"] = "negative_equal_weight_total_travel_time_s"
    return result

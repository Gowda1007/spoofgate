import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Any, Tuple

POLICY_FILE = Path(__file__).parent.parent / "data" / "policy" / "campus_policy.json"


class ContextPolicyEngine:
    """Evaluates context (Access Zone, Campus Time Schedule, User Role) post-biometrics."""

    def __init__(self):
        self._load()

    def _load(self):
        if POLICY_FILE.exists():
            try:
                self.policy = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
            except Exception:
                self.policy = {"users": {}, "zones": {}}
        else:
            self.policy = {"users": {}, "zones": {}}

    def evaluate_access(self, user_id: str, zone: str = "campus_gate", time_str: str = None) -> Tuple[str, str, Dict[str, Any]]:
        """
        Returns: (Decision: "ALLOW" | "REQUEST_VERIFICATION" | "DENY", ReasonCode: str, ContextMetadata: dict)
        Enforces Clock-Tamper Guard: Only allows simulated time when DEMO_SIMULATION_MODE=true.
        """
        self._load()
        users = self.policy.get("users", {})
        zones = self.policy.get("zones", {})

        demo_sim_mode = os.getenv("DEMO_SIMULATION_MODE", "true").lower() == "true"
        clock_source = "HARDWARE_RTC_ENFORCED"

        if demo_sim_mode and time_str:
            evaluated_time = time_str
            clock_source = "SIMULATED_DEMO_CLOCK"
        else:
            evaluated_time = datetime.datetime.now().strftime("%H:%M")
            clock_source = "HARDWARE_RTC_ENFORCED"

        user_info = users.get(user_id)
        if not user_info:
            try:
                from .database import db_get_user
                db_u = db_get_user(user_id)
                if db_u and db_u.get("is_active"):
                    zones_list = [z.strip() for z in db_u.get("allowed_zones", "").split(",") if z.strip()]
                    role_str = (db_u.get("role") or "student").lower()
                    if "faculty" in role_str or "prof" in role_str:
                        canonical_role = "faculty"
                    elif "admin" in role_str or "security" in role_str:
                        canonical_role = "admin"
                    elif "research" in role_str:
                        canonical_role = "researcher"
                    else:
                        canonical_role = "student"
                    user_info = {
                        "role": canonical_role,
                        "allowed_zones": zones_list,
                        "status": "ACTIVE",
                        "schedule": {"start": "00:00", "end": "23:59"} if canonical_role in ("faculty", "admin") else {"start": "06:00", "end": "22:00"}
                    }
            except Exception:
                pass

        if not user_info:
            return "DENY", "USER_NOT_FOUND_IN_POLICY", {"schedule_ok": False, "zone_ok": False}

        if user_info.get("status") != "ACTIVE":
            return "DENY", "ACCOUNT_REVOKED_OR_SUSPENDED", {"status": user_info.get("status")}

        # 1. Zone Clearance Check
        allowed_zones = user_info.get("allowed_zones", [])
        zone_info = zones.get(zone, {})
        if zone not in allowed_zones:
            return "DENY", "UNAUTHORIZED_ZONE", {
                "user_role": user_info.get("role"),
                "zone_requested": zone,
                "reason": f"Role '{user_info.get('role')}' does not have clearance for '{zone}'"
            }

        if zone_info.get("requires_faculty") and user_info.get("role") != "faculty":
            return "DENY", "RESTRICTED_FACULTY_ZONE", {"zone": zone}

        # 2. Campus Schedule Check
        if zone_info.get("allow_24_7"):
            return "ALLOW", "AUTHORIZED_24_7_CAMPUS_ACCESS", {"zone": zone, "schedule": "24_7"}

        sched = user_info.get("schedule", {"start": "08:00", "end": "18:00"})
        start_h, start_m = map(int, sched.get("start", "08:00").split(":"))
        end_h, end_m = map(int, sched.get("end", "18:00").split(":"))
        cur_h, cur_m = map(int, evaluated_time.split(":"))

        cur_mins = cur_h * 60 + cur_m
        start_mins = start_h * 60 + start_m
        end_mins = end_h * 60 + end_m

        # If inside normal hours -> ALLOW
        if start_mins <= cur_mins <= end_mins:
            return "ALLOW", "SCHEDULE_AUTHORIZED", {
                "window": f"{sched.get('start', '08:00')} - {sched.get('end', '18:00')}",
                "evaluated_time": evaluated_time,
                "clock_source": clock_source
            }

        # Outside hours -> REQUEST_VERIFICATION (step-up challenge)
        return "REQUEST_VERIFICATION", "AFTER_HOURS_POLICY_TRIGGER", {
            "window": f"{sched.get('start', '08:00')} - {sched.get('end', '18:00')}",
            "evaluated_time": evaluated_time,
            "clock_source": clock_source,
            "next_step": "OTP"
        }

    def update_user_access(self, user_id: str, role: str, allowed_zones: str):
        """Updates or registers user permissions in campus_policy.json."""
        self._load()
        if "users" not in self.policy:
            self.policy["users"] = {}
        zones_list = [z.strip() for z in allowed_zones.split(",") if z.strip()]
        role_str = role.lower()
        if "faculty" in role_str or "prof" in role_str:
            canonical_role = "faculty"
        elif "admin" in role_str or "security" in role_str:
            canonical_role = "admin"
        elif "research" in role_str:
            canonical_role = "researcher"
        else:
            canonical_role = "student"

        if user_id in self.policy["users"]:
            self.policy["users"][user_id]["role"] = canonical_role
            self.policy["users"][user_id]["allowed_zones"] = zones_list
        else:
            self.policy["users"][user_id] = {
                "role": canonical_role,
                "department": "Biometric Access Control",
                "allowed_zones": zones_list,
                "schedule": {"start": "00:00", "end": "23:59"} if canonical_role in ("faculty", "admin") else {"start": "06:00", "end": "22:00"},
                "status": "ACTIVE"
            }
        try:
            POLICY_FILE.write_text(json.dumps(self.policy, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"[POLICY] Failed to save updated campus_policy.json: {e}")

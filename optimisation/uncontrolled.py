"""Uncontrolled reference schedule: what users would do without FrostGrid.

Each appliance runs ``required_slots`` consecutive slots starting at ``requested_slot``,
regardless of capacity or priority. This is the "before" picture for peak metrics; it is
not a schedule to publish and is not checked against capacity here.
"""

from optimisation.models import Assignment
from optimisation.problem import Problem


def uncontrolled_assignment(problem: Problem) -> Assignment:
    """appliance_id → consecutive slots starting at its requested_slot."""
    return {
        app.appliance_id: tuple(range(app.requested_slot, app.requested_slot + app.required_slots))
        for app in problem.appliances
    }

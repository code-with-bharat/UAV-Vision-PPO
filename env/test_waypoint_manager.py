"""Test for env/waypoint_manager.py. Run: python -m env.test_waypoint_manager"""
import numpy as np 
from env.waypoint_manager import WaypointMission

def main():  
    mission = WaypointMission([[10,0,5],[10,10,5],[0,10,5],[0,0,5]])
    drone = np.array([0,0,5], dtype=np.float32)
    print("WP1:", mission.current_waypoint)
    print("Goal:", mission.get_relative_goal_vector(drone))
    assert np.allclose(mission.get_relative_goal_vector(drone), [10,0,0])
    drone[:] = [9.5,0,5]; mission.update(drone); assert mission.current_waypoint_number == 2
    drone[:] = [10,9.5,5]; mission.update(drone); assert mission.current_waypoint_number == 3
    drone[:] = [0.5,10,5]; mission.update(drone); assert mission.current_waypoint_number == 4
    drone[:] = [0,0.5,5]; mission.update(drone); assert mission.mission_complete
    print("Mission complete:", mission.mission_complete)
    print("ALL WAYPOINT TESTS PASSED")

if __name__ == "__main__": main()
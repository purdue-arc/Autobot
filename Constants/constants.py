from enum import Enum, auto, StrEnum

# TODO:
# opencv, homography, 2D kalmann fitlering, state machine, target heading on Python Constants
# TODO:
# create a C++ constants file
# drive and PID, Weapon, and IMU/Accelerometer Data on C++ constants file

class constant(Enum):
    max_drive_motors = 1726      #RPM
    max_weapon_motor = 40000     #RPM
    max_drive_speed = auto()     
    max_turn_speed = auto()
    pid_proportional_gain = auto()
    pid_integral_gain = auto()
    homography_matrix = auto()

class Drive(Enum):
    front_drive = auto()
    back_drive = auto()
    wheels = auto()
    max_drive_speed = auto()
    max_turn_speed = auto()


class Weapons(Enum):
    max_drive_motors = 1726             #RPM
    max_weapon_motor = 40000            #RPM
    friction_coefficient = auto()       #calculate it later

class KalmanFiltering(Enum):
    # add bullshit later
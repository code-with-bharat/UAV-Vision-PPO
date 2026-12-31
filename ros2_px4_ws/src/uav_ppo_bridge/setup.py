from setuptools import find_packages, setup

package_name = 'uav_ppo_bridge'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bharat',
    maintainer_email='bharat@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
		'sensor_test_node = uav_ppo_bridge.sensor_test_node:main',
		'observation_validator_node = uav_ppo_bridge.observation_validator_node:main',
		'live_ppo8_inference_node = uav_ppo_bridge.live_ppo8_inference_node:main',
		'offboard_test_node = uav_ppo_bridge.offboard_test_node:main',
		'offboard_position_test_node = uav_ppo_bridge.offboard_position_test_node:main',
		'ppo8_px4_bridge_node = uav_ppo_bridge.ppo8_px4_bridge_node:main',
		'ppo8_direction_test_node = uav_ppo_bridge.ppo8_direction_test_node:main',
		'ppo8_observation_diagnostic_node = uav_ppo_bridge.ppo8_observation_diagnostic_node:main',
		'farm_flight_test_node = uav_ppo_bridge.farm_flight_test_node:main',
		'farmppo_px4_bridge_node = uav_ppo_bridge.farmppo_px4_bridge_node:main',
		'deterministic_coverage_node = uav_ppo_bridge.deterministic_coverage_node:main',
        ],
    },
)

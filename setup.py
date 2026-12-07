from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'f1tenth_final_project_sakhir'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
        (os.path.join('share', package_name, 'maps'), glob('maps/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Sishir Tamang',
    maintainer_email='sishir.tamang@example.com',
    description='F1Tenth Final Project - Reactive Follow-the-Gap Competition (Sakhir, Group 2)',
    license='MIT',
    entry_points={
        'console_scripts': [
            'static_ftg_node = f1tenth_final_project_sakhir.static_ftg_node:main',
            'multi_agent_ftg_node = f1tenth_final_project_sakhir.multi_agent_ftg_node:main',
        ],
    },
)

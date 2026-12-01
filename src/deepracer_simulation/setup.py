from setuptools import setup
import os
from glob import glob

package_name = 'deepracer_simulation'

# Helper function to recursively find all files in a directory
# and map them to the correct install location
def generate_data_files(share_path, source_dir):
    data_files = []
    for root, dirs, files in os.walk(source_dir):
        if not files:
            continue
        
        # The install path is: share/<package_name>/<source_dir>/<subfolder>/...
        # We calculate the relative path from the source_dir
        install_path = os.path.join(share_path, root)
        
        # The source files are the full paths to the files
        source_files = [os.path.join(root, f) for f in files]
        
        data_files.append((install_path, source_files))
    return data_files

# Base data files (package.xml, resource index, launch files, urdf)
data_files_list = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    (os.path.join('share', package_name, 'urdf'), glob('urdf/*')),
]

# Add the recursive meshes files (Meshes, Models, Worlds)
data_files_list.extend(generate_data_files(os.path.join('share', package_name), 'meshes'))
data_files_list.extend(generate_data_files(os.path.join('share', package_name), 'models')) 
data_files_list.extend(generate_data_files(os.path.join('share', package_name), 'worlds')) 

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=data_files_list,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Iker Moreno Ochoa',
    maintainer_email='ikermor1010@gmail.com',
    description='DreamRacer: AWS DeepRacer simulation for ROS 2 Jazzy / Gazebo Harmonic with DreamerV3 and PPO training',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
        ],
    },
)

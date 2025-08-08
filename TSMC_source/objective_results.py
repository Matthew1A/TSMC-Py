import matplotlib.pyplot as plt
import open3d as o3d
import numpy as np
import os
import subprocess
import json
import numpy as np


path = "./figures"
if not os.path.exists(path):
    os.makedirs(path)
param_sets = []
datasets = ["arena4"]
for num_eigenvectors in range (2, 31):
    #param_sets.append({'dataset': 'answering', 'num_frames': 10, 'num_centers': 2000, 'firstIndex': 0, 'lastIndex': 9,
    # 'displacement_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/output/answering_2000/reference', 'output_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/output/answering_2000/reference', 'reference_mesh_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/Data/answering_2000/reference_mesh/decoded_decimated_reference_mesh.obj',
    # 'num_eigenvectors': num_eigenvectors, 'input_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/output/answering_2000/reference', 'dynamic_static_path': 'path/answering'})

    #param_sets.append({'dataset': 'drinking', 'num_frames': 7, 'num_centers': 1000, 'firstIndex': 0, 'lastIndex': 6,
    #                   'displacement_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/output/drinking_1000/reference',
    #                   'output_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/output/drinking_1000/reference',
    #                   'reference_mesh_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/Data/drinking_1000/reference_mesh/decoded_decimated_reference_mesh.obj',
    #                   'num_eigenvectors': num_eigenvectors,
    #                   'input_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/output/drinking_1000/reference',
    #                   'dynamic_static_path': 'path/drinking'})

    param_sets.append({'dataset': 'arena4', 'num_frames': 10, 'num_centers': 2000, 'firstIndex': 0, 'lastIndex': 9,
                       'displacement_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/output/arena4_2000/reference',
                       'output_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/output/arena4_2000/reference',
                       'reference_mesh_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/Data/arena4_2000/reference_mesh/decoded_decimated_reference_mesh.obj',
                       'num_eigenvectors': num_eigenvectors,
                       'input_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/output/arena4_2000/reference',
                       'dynamic_static_path': 'path/arena4'})

    #param_sets.append({'dataset': 'sitting', 'num_frames': 10, 'num_centers': 2000, 'firstIndex': 0, 'lastIndex': 9,
    #                                     'displacement_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/output/sitting_2000/reference',
    #                                     'output_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/output/sitting_2000/reference',
    #                                     'reference_mesh_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/Data/sitting_2000/reference_mesh/decoded_decimated_reference_mesh.obj',
    #                                     'num_eigenvectors': num_eigenvectors,
    #                                     'input_path': '../tvm-editing/TVMEditor.Test/bin/Release/net5.0/output/sitting_2000/reference',
    #                                     'dynamic_static_path': 'path/sitting'})

for params in param_sets:
    print(params)

bitrate_mbps_dict = {dataset: [] for dataset in datasets}
SSIM_depth = {dataset: [] for dataset in datasets}
SSIM_color = {dataset: [] for dataset in datasets}
decoding_time_dict = {dataset: [] for dataset in datasets}
reference_bitrate_dict = {dataset: [] for dataset in datasets}
displacements_bitrate_dict = {dataset: [] for dataset in datasets}
static_backgrounds_bitrate_dict = {dataset: [] for dataset in datasets}

for params in param_sets:
    dataset_name = params['dataset']
    print(f"Running dataset: {dataset_name}, num_eigenvectors = {params['num_eigenvectors']}")

    compress_displacements_cmd = [
        "python", "compress_displacements.py",
        "--dataset", params['dataset'],
        "--num_frames", str(params['num_frames']),
        "--num_eigenvectors", str(params['num_eigenvectors']),
        "--displacement_path", str(params['displacement_path']),
        "--output_path", str(params['output_path']),
        "--firstIndex", str(params['firstIndex']),
        "--lastIndex", str(params['lastIndex']),
        "--reference_mesh_path", params['reference_mesh_path']
    ]

    result = subprocess.run(compress_displacements_cmd, text=True, capture_output=True)
    #print(result)
    evaluation_cmd = [
        "python", "evaluation.py",
        "--dataset", params['dataset'],
        "--num_frames", str(params['num_frames']),
        "--num_centers", str(params['num_centers']),
        "--input_path", str(params['input_path']),
        "--dynamic_static_path", str(params['dynamic_static_path']),
        "--firstIndex", str(params['firstIndex']),
        "--lastIndex", str(params['lastIndex']),
        "--reference_mesh_path", params['reference_mesh_path']
    ]

    result = subprocess.run(evaluation_cmd, text=True, capture_output=True)
    #print(result)
    try:
        json_output = result.stdout.strip().split("\n")[-1]
        data = json.loads(json_output)
        print(f" bitrate : {data['bitrate_mbps']} Mbps, SSIM_depth: {data['SSIM_depth_mean']}, SSIM_color: {data['SSIM_color_mean']},decoding time per frame: {data['decoding_time']} ms, bitrate composition: reference_bitrate {data['reference_bitrate']}, displacements_bitrate {data['displacements_bitrate']}, static_backgrounds_bitrate {data['static_backgrounds_bitrate']}")
        bitrate_mbps_dict[dataset_name].append(data["bitrate_mbps"])
        SSIM_depth[dataset_name].append(data["SSIM_depth_mean"])
        SSIM_color[dataset_name].append(data["SSIM_color_mean"])
        decoding_time_dict[dataset_name].append(data["decoding_time"])
        reference_bitrate_dict[dataset_name].append(data["reference_bitrate"])
        displacements_bitrate_dict[dataset_name].append(data["displacements_bitrate"])
        static_backgrounds_bitrate_dict[dataset_name].append(data["static_backgrounds_bitrate"])
    except (json.JSONDecodeError, KeyError) as e:
        print(f"Failed to parse output for dataset {dataset_name}, num_eigenvectors = {params['num_eigenvectors']}: {e}")

# Convert lists to NumPy arrays
bitrate_mbps_arrays = {dataset: np.array(bitrate_mbps_dict[dataset]) for dataset in datasets}
SSIM_depth_arrays = {dataset: np.array(SSIM_depth[dataset]) for dataset in datasets}
SSIM_color_arrays = {dataset: np.array(SSIM_color[dataset]) for dataset in datasets}
decoding_time_arrays = {dataset: np.array(decoding_time_dict[dataset]) for dataset in datasets}
reference_bitrate_array = {dataset: np.array(reference_bitrate_dict[dataset]) for dataset in datasets}
displacements_bitrate_array = {dataset: np.array(displacements_bitrate_dict[dataset]) for dataset in datasets}
static_backgrounds_bitrate_array = {dataset: np.array(static_backgrounds_bitrate_dict[dataset]) for dataset in datasets}



# Print results
'''
for dataset in datasets:
    print(f"Dataset: {dataset}")
    print("  Bitrate (Mbps):", bitrate_mbps_arrays[dataset])
    print("  Mean d2s:", d2s_mean_arrays[dataset])
    print("  First d2s:", d2s_first_arrays[dataset])
    print("  Decoding time:", decoding_time_arrays[dataset])
'''

for dataset in datasets:
    print(f"Dataset: {dataset}")
    print("  Bitrate (Mbps):", ', '.join(f"{x:.6f}" for x in bitrate_mbps_arrays[dataset]))
    print("  SSIM depth:", ', '.join(f"{x:.6f}" for x in SSIM_depth[dataset]))
    print("  SSIM color:", ', '.join(f"{x:.6f}" for x in SSIM_color[dataset]))
    print("  Decoding time:", ', '.join(f"{x:.6f}" for x in decoding_time_arrays[dataset]))
    print("  Reference bitrate:", ', '.join(f"{x:.4f}" for x in reference_bitrate_array[dataset]))
    print("  Displacements bitrate:", ', '.join(f"{x:.4f}" for x in displacements_bitrate_array[dataset]))
    print("  Static backgrounds bitrate:", ', '.join(f"{x:.4f}" for x in static_backgrounds_bitrate_array[dataset]))
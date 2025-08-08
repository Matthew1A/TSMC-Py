from copy import deepcopy

import open3d as o3d
import numpy as np
import argparse
import re
import os
import pymeshlab

from util import get_selected_parts, find_planar_surfaces, find_connected_components, build_triangle_adjacency, is_planar_group, extract_mesh_from_group, compute_D2_psnr, subdivide_surface_fitting
import subprocess

parser = argparse.ArgumentParser(description="Differentiate orignal scene meshes into static background and dynamic parts")
parser.add_argument('--mesh_path', type=str, required=True, help="Paths to meshes")
parser.add_argument('--output_path', type=str, required=True, help="Paths to store output static background and dynmaic parts")
parser.add_argument('--num_blocks', type=int, nargs=3, help="Number of blocks in each dimension (e.g., --num_blocks 5 5 5)")
parser.add_argument('--dynamic_threshold', type=float, default=0.9, help="Dynamic threshold value (default: 0.9)")
parser.add_argument('--comparison_tolerance', type=float, default=0.000005, help="Comparison tolerance (default: 0.000005)")

args = parser.parse_args()
mesh_path = args.mesh_path
output_path = args.output_path
num_blocks = args.num_blocks
dynamic_threshold = args.dynamic_threshold
comparison_tolerance = args.comparison_tolerance


re_pattern = re.compile('.+?(\d+)\.([a-zA-Z0-9+])')

obj_files = [f for f in os.listdir(mesh_path) if f.endswith('.obj')]
obj_files = sorted(obj_files, key=lambda x: int(re_pattern.match(x).groups()[0]))
#print(obj_files)

mesh_first = os.path.join(mesh_path, obj_files[0])
mesh_last = os.path.join(mesh_path, obj_files[-1])

# Parameters
#num_blocks = [5, 5, 5]  
#dynamic_threshold = 0.9
#comparison_tolerance = 0.000005


meshes = [o3d.io.read_triangle_mesh(os.path.join(mesh_path, f)) for f in obj_files]
#print(meshes)

aabb = meshes[0].get_axis_aligned_bounding_box()
for mesh in meshes[1:]:
    aabb += mesh.get_axis_aligned_bounding_box()

min_bound = aabb.min_bound
max_bound = aabb.max_bound
block_size = [(max_bound[i] - min_bound[i]) / num_blocks[i] for i in range(3)]

aabb.color = (1, 0, 0)

# Visualize meshes and AABB
#o3d.visualization.draw_geometries([meshes[0], aabb])




lines = []
points = []

for i in range(num_blocks[0] + 1):  # X divisions
    for j in range(num_blocks[1] + 1):  # Y divisions
        for k in range(num_blocks[2] + 1):  # Z divisions
            # Current grid point
            x = min_bound[0] + i * block_size[0]
            y = min_bound[1] + j * block_size[1]
            z = min_bound[2] + k * block_size[2]
            points.append([x, y, z])

# Map points to indices for lines
points = np.array(points)
idx = lambda i, j, k: i * (num_blocks[1] + 1) * (num_blocks[2] + 1) + j * (num_blocks[2] + 1) + k

# Add lines for block edges
for i in range(num_blocks[0] + 1):
    for j in range(num_blocks[1] + 1):
        for k in range(num_blocks[2]):
            lines.append([idx(i, j, k), idx(i, j, k + 1)])
for i in range(num_blocks[0] + 1):
    for j in range(num_blocks[1]):
        for k in range(num_blocks[2] + 1):
            lines.append([idx(i, j, k), idx(i, j + 1, k)])
for i in range(num_blocks[0]):
    for j in range(num_blocks[1] + 1):
        for k in range(num_blocks[2] + 1):
            lines.append([idx(i, j, k), idx(i + 1, j, k)])

# Create LineSet for visualization
line_set = o3d.geometry.LineSet()
line_set.points = o3d.utility.Vector3dVector(points)
line_set.lines = o3d.utility.Vector2iVector(lines)

# Visualize mesh with block boundaries
#o3d.visualization.draw_geometries([meshes[0], line_set])



def get_block_index(point):
    return tuple(int((point[i] - min_bound[i]) / block_size[i]) for i in range(3))


def is_block_dynamic(points1, points2, threshold, tolerance):
    if not len(points1) or not len(points2):  
        return True
    
    points1 = np.array(points1)
    points2 = np.array(points2)
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points2)
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)

    differing_points = 0

    for point in points1:
        [k, idx, dist] = pcd_tree.search_knn_vector_3d(point, 1)
        if k == 0 or dist[0] > tolerance: 
            differing_points += 1

    #print(differing_points)
    return (differing_points / len(points1)) > threshold

occupancy_maps = [{} for _ in meshes]

for t, mesh in enumerate(meshes):
    points = np.asarray(mesh.vertices)
    for point in points:
        block_index = get_block_index(point)
        if block_index not in occupancy_maps[t]:
            occupancy_maps[t][block_index] = []
        occupancy_maps[t][block_index].append(point)
 
all_blocks = set.union(*(set(occupancy.keys()) for occupancy in occupancy_maps))
dynamic_blocks = set()
static_blocks = set()

for block in all_blocks:
    is_dynamic = False
    for t in range(1, len(meshes)): # there is a bug...
        if is_block_dynamic(
            occupancy_maps[0].get(block, []),
            occupancy_maps[len(meshes)-1].get(block, []),
            threshold=dynamic_threshold,
            tolerance=comparison_tolerance,
        ):
            is_dynamic = True
            break
    if is_dynamic:
        dynamic_blocks.add(block)
    else:
        static_blocks.add(block)

print(len(dynamic_blocks), len(static_blocks))


def verts_to_hash(vs):
    return np.array([f"{x:.6f}_{y:.6f}_{z:.6f}" for x, y, z in vs])


output_canonicalized = os.path.join(output_path, 'ground_truth', 'canonicalized')
os.makedirs(output_canonicalized, exist_ok=True)
for t, mesh in enumerate(meshes):
    print(f"Dealing with mesh {obj_files[t]}...")
    static_points = []
    dynamic_points = []
    points = np.asarray(mesh.vertices)
    for i, point in enumerate(points):
        block_index = get_block_index(point)
        if block_index in static_blocks:
            static_points.append(i)
        elif block_index in dynamic_blocks:
            dynamic_points.append(i)
            
    dynamic_mesh, static_mesh = get_selected_parts(mesh, dynamic_points, static_points)
    
    #o3d.visualization.draw_geometries([dynamic_mesh])
    #rint(os.path.join(output_path, 'dynamic', f'mesh_0{t:03}_raw.obj'))
    output_dynamic = os.path.join(output_path, 'dynamic')
    os.makedirs(output_dynamic, exist_ok=True)

    output_file = os.path.join(output_dynamic, f'mesh_0{t:03}_raw.obj')
    o3d.io.write_triangle_mesh(output_file, dynamic_mesh, write_vertex_normals=False, write_vertex_colors=False, write_triangle_uvs=False)

    output_original = os.path.join(output_path, 'ground_truth')
    os.makedirs(output_original, exist_ok=True)
    output_gtfile = os.path.join(output_original, f'mesh_0{t:03}.obj')
    o3d.io.write_triangle_mesh(output_gtfile, mesh, write_vertex_normals=False, write_vertex_colors=False, write_triangle_uvs=False)


    print("planar groups")
    planar_groups = find_planar_surfaces(dynamic_mesh, tolerance_deg=170)
    print(planar_groups.__len__())
    
    planar_meshes = [extract_mesh_from_group(dynamic_mesh, group) for group in planar_groups]
    print("1")
    deleted_mesh = o3d.geometry.TriangleMesh()
    for i, planar_mesh in enumerate(planar_meshes):
        deleted_mesh += planar_mesh
        
    #o3d.visualization.draw_geometries([deleted_mesh])
    
    o3d.io.write_triangle_mesh(os.path.join(output_dynamic, f'mesh_0{t:03}_deleted_normal.obj'), deleted_mesh, write_vertex_normals=False, write_vertex_colors=False, write_triangle_uvs=False)
    mesh_raw = o3d.io.read_triangle_mesh(os.path.join(output_dynamic, f'mesh_0{t:03}_raw.obj'))
    mesh = o3d.io.read_triangle_mesh(os.path.join(output_dynamic, f'mesh_0{t:03}_deleted_normal.obj'))
    vertices_raw = np.asarray(mesh_raw.vertices)
    vertices = np.asarray(mesh.vertices)
    v_raw = np.round(vertices_raw, 6)
    v = np.round(vertices, 6)

    hash_raw = verts_to_hash(v_raw)
    hash_current = set(verts_to_hash(v))

    #diff_vertices_mask = np.any(vertices_raw[:, None] != vertices, axis=2).all(axis=1)
    #diff_vertices = vertices_raw[diff_vertices_mask]
    #diff_indices = np.where(diff_vertices_mask)[0]
    #diff_mesh = mesh_raw.select_by_index(diff_indices)
    mask = np.array([h not in hash_current for h in hash_raw])
    diff_indices = np.where(mask)[0]
    diff_mesh = mesh_raw.select_by_index(diff_indices)
    print(diff_mesh)
    o3d.io.write_triangle_mesh(os.path.join(output_dynamic, f'mesh_0{t:03}_before_delete_pieces.obj'), diff_mesh, write_vertex_normals=False, write_vertex_colors=False, write_triangle_uvs=False)
    
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(os.path.join(output_dynamic, f'mesh_0{t:03}_before_delete_pieces.obj'))
    ms.meshing_remove_connected_component_by_face_number(mincomponentsize = 1500)
    ms.save_current_mesh(os.path.join(output_dynamic, f'mesh_0{t:03}.obj'))

    mesh_remove_face_number = o3d.io.read_triangle_mesh(os.path.join(output_dynamic, f'mesh_0{t:03}.obj'))
    #o3d.visualization.draw_geometries([mesh_remove_face_number])
    
    vertices_with_pieces = np.asarray(diff_mesh.vertices)
    vertices_without_pieces = np.asarray(mesh_remove_face_number.vertices)
    hash_with = verts_to_hash(vertices_with_pieces)
    hash_without = set(verts_to_hash(vertices_without_pieces))
    
    #diff_vertices_mask = np.any(vertices_with_pieces[:, None] != vertices_without_pieces, axis=2).all(axis=1)
    mask = np.array([h not in hash_without for h in hash_with])
    diff_indices = np.where(mask)[0]
    
    #diff_vertices = vertices_with_pieces[diff_vertices_mask]
    #diff_indices = np.where(diff_vertices_mask)[0]
    
    #pieces_mesh = diff_mesh.select_by_index(diff_indices)
    pieces_mesh = diff_mesh.select_by_index(diff_indices)
    static_mesh  = static_mesh + pieces_mesh
    static_mesh  = static_mesh + deleted_mesh

    o3d.io.write_triangle_mesh(os.path.join(output_dynamic, f'mesh_0{t:03}.obj'), mesh_remove_face_number, write_vertex_normals=False, write_vertex_colors=False, write_triangle_uvs=False)
    output_static = os.path.join(output_path, 'static')
    os.makedirs(output_static, exist_ok=True)
    #o3d.io.write_triangle_mesh(os.path.join(output_static, f'mesh_0{t:03}_static.obj'), static_mesh, write_vertex_normals=False, write_vertex_colors=False, write_triangle_uvs=False)

    if t == 0:
        canonicalized_background = deepcopy(static_mesh)
        o3d.io.write_triangle_mesh(
            os.path.join(output_canonicalized, f'mesh_{t:03}.obj'),
            mesh_remove_face_number + canonicalized_background,
            write_vertex_normals=False, write_vertex_colors=False, write_triangle_uvs=False
        )
        o3d.io.write_triangle_mesh(os.path.join(output_static, f'mesh_0{t:03}_static.obj'), canonicalized_background, write_vertex_normals=False, write_vertex_colors=False, write_triangle_uvs=False)
    else:
        decimated_static_mesh = o3d.geometry.TriangleMesh.simplify_quadric_decimation(static_mesh, round(np.array(static_mesh.triangles).__len__() * 0.25), boundary_weight=1)
        print(compute_D2_psnr(static_mesh, canonicalized_background))
        aligned_background = subdivide_surface_fitting(decimated_static_mesh, canonicalized_background, iterations=1)
        print(compute_D2_psnr(aligned_background, canonicalized_background))
        #merged = mesh_remove_face_number + aligned_background
        merged = mesh_remove_face_number + canonicalized_background
        o3d.io.write_triangle_mesh(
            os.path.join(output_canonicalized, f'mesh_0{t:03}.obj'),
            merged,
            write_vertex_normals=False, write_vertex_colors=False, write_triangle_uvs=False
        )
        o3d.io.write_triangle_mesh(os.path.join(output_static, f'mesh_0{t:03}_static.obj'), aligned_background, write_vertex_normals=False, write_vertex_colors=False, write_triangle_uvs=False)
    mesh_remove_face_number.compute_triangle_normals()
    static_mesh.compute_triangle_normals()

    scene_area = static_mesh.get_surface_area()
    part_area = mesh_remove_face_number.get_surface_area()
    area_ratio = part_area / scene_area
    print("Surface Area Ratio:", area_ratio)

    vertex_ratio = len(mesh_remove_face_number.vertices) / len(static_mesh.vertices)
    face_ratio = len(mesh_remove_face_number.triangles) / len(static_mesh.triangles)
    print("Vertex Ratio:", vertex_ratio)
    print("Face Ratio:", face_ratio)


    if t == 0:
        result = subprocess.run([
            '../draco/build/draco_encoder',
            '-i', os.path.join(output_static, f'mesh_0{t:03}_static.obj'),
            '-o', os.path.join(output_static, f'static_backgrounds.drc'),
            '-qp', str('14'),
            '-cl', '7'
        ], capture_output=True, text=True)
        print(result.stdout)
        print(result.stderr)

        result = subprocess.run([
            '../draco/build/draco_decoder',
            '-i', os.path.join(output_static, f'static_backgrounds.drc'),
            '-o', os.path.join(output_static, f'static_backgrounds.obj')
        ], capture_output=True, text=True)
        print(result.stdout)
        print(result.stderr)
            


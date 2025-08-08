import math
from copy import deepcopy
import open3d as o3d
import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import cupy as cp
import trimesh
from scipy.spatial.distance import directed_hausdorff
from tqdm import tqdm
from scipy.sparse import coo_matrix, lil_matrix, save_npz, vstack, diags, identity
import cupyx
import cupyx.scipy.sparse
from cupyx.scipy.sparse.linalg import cg
import time
import re
import point_cloud_utils as pcu
import matplotlib.cm as cm
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr
import cv2


def draw_centers(centers, radius, color):
    spheres = []
    sphere_radius = radius 
    
    for point in centers:
        mesh_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
        mesh_sphere.compute_vertex_normals()
        
        mesh_sphere.translate(point)
        
        spheres.append(mesh_sphere)
    
    all_spheres = o3d.geometry.TriangleMesh()
    for sphere in spheres:
        all_spheres += sphere
    
    all_spheres.paint_uniform_color(color) 
    
    o3d.visualization.draw_geometries([all_spheres])


def draw_centers_with_mesh(centers, radius, color, mesh):
    spheres = []
    sphere_radius = radius 
    
    for point in centers:
        mesh_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
        mesh_sphere.compute_vertex_normals()
        
        #mesh_sphere.translate(point + [0,1,-0.2])
        mesh_sphere.translate(point)
        spheres.append(mesh_sphere)
    
    all_spheres = o3d.geometry.TriangleMesh()
    for sphere in spheres:
        all_spheres += sphere
    
    all_spheres.paint_uniform_color(color) 
    
    
    mesh.compute_vertex_normals()
    o3d.visualization.draw_geometries([all_spheres, mesh])


def extract_number(filename):
    match = re.search(r'(\d+)', filename)
    return int(match.group(1)) if match else float('inf')


def get_selected_parts(mesh, dynamic_indices, static_indices):
    selected_vertex_indices = dynamic_indices 
    
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    selected_indices_set = set(selected_vertex_indices)
    
    new_vertex_indices = {}
    new_index_counter = 0
    
    new_vertices = []
    new_triangles = []
    
    for tri in triangles:
        in_selected = [v in selected_indices_set for v in tri]
        if sum(in_selected) >= 1: 
            new_triangle = []
            for v in tri:
                if v not in new_vertex_indices:
                    new_vertex_indices[v] = new_index_counter
                    new_vertices.append(vertices[v])
                    new_index_counter += 1
                new_triangle.append(new_vertex_indices[v])
            new_triangles.append(new_triangle)
    
    dynamic_mesh = o3d.geometry.TriangleMesh(
        vertices=o3d.utility.Vector3dVector(new_vertices),
        triangles=o3d.utility.Vector3iVector(new_triangles)
    )
    
    dynamic_mesh.compute_vertex_normals()
    
    dynamic_mesh.paint_uniform_color([0.4, 0.4, 0.4])
    
    static_mesh = mesh.select_by_index(static_indices)
    static_mesh.compute_vertex_normals()
    return dynamic_mesh, static_mesh

def find_planar_surfaces(mesh, tolerance_deg=5):
    mesh.compute_triangle_normals()
    normals = np.asarray(mesh.triangle_normals)

    connected_components = find_connected_components(mesh)
    #print(connected_components.__len__())

    planar_groups = []
    for component in connected_components:
        if is_planar_group(normals, component, tolerance_deg):
            planar_groups.append(component)

    return planar_groups


def find_connected_components(mesh):
    triangle_adjacency = build_triangle_adjacency(mesh)
    triangles = np.asarray(mesh.triangles)

    visited = set()
    connected_components = []

    for i in range(len(triangles)):
        if i in visited:
            continue

        component = [i]
        visited.add(i)

        queue = [i]
        while queue:
            current = queue.pop(0)
            for neighbor in triangle_adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
                    component.append(neighbor)

        connected_components.append(component)

    return connected_components

def build_triangle_adjacency(mesh):
    triangles = np.asarray(mesh.triangles)
    edges_to_triangles = defaultdict(list)

    for tri_idx, triangle in enumerate(triangles):
        edges = [
            tuple(sorted([triangle[0], triangle[1]])),
            tuple(sorted([triangle[1], triangle[2]])),
            tuple(sorted([triangle[2], triangle[0]])),
        ]
        for edge in edges:
            edges_to_triangles[edge].append(tri_idx)

    triangle_neighbors = defaultdict(set)
    for edge, tri_indices in edges_to_triangles.items():
        if len(tri_indices) > 1:  
            for tri_a in tri_indices:
                for tri_b in tri_indices:
                    if tri_a != tri_b:
                        triangle_neighbors[tri_a].add(tri_b)

    return triangle_neighbors

def is_planar_group(normals, component, tolerance_deg):
    reference_normal = normals[component[0]]
    for triangle_idx in component:
        normal = normals[triangle_idx]
        angle = np.arccos(np.clip(np.dot(reference_normal, normal), -1.0, 1.0))
        angle_deg = np.degrees(angle)
        if angle_deg > tolerance_deg:
            return False
    return True

def extract_mesh_from_group(mesh, group):
    triangles = np.asarray(mesh.triangles)
    vertices = np.asarray(mesh.vertices)

    sub_triangles = triangles[group]
    unique_vertex_indices = np.unique(sub_triangles)
    vertex_map = {old_idx: new_idx for new_idx, old_idx in enumerate(unique_vertex_indices)}

    remapped_triangles = np.array([[vertex_map[vid] for vid in triangle] for triangle in sub_triangles])
    sub_vertices = vertices[unique_vertex_indices]

    sub_mesh = o3d.geometry.TriangleMesh()
    sub_mesh.vertices = o3d.utility.Vector3dVector(sub_vertices)
    sub_mesh.triangles = o3d.utility.Vector3iVector(remapped_triangles)

    return sub_mesh


def compute_mv_weights_gpu(vertices, adjacency_list):
    n = len(vertices)
    row, col = [], []

    for i in range(n):
        neighbors = adjacency_list[i]
        row.extend([i] * len(neighbors))
        col.extend(neighbors)

    row = np.array(row, dtype=np.int32)
    col = np.array(col, dtype=np.int32)

    vertices_gpu = cp.asarray(vertices)
    vi_gpu = vertices_gpu[row]
    vj_gpu = vertices_gpu[col]

    diff_gpu = vj_gpu - vi_gpu
    dist_gpu = cp.linalg.norm(diff_gpu, axis=1) + 1e-8
    weights_gpu = 1.0 / dist_gpu

    # Transfer to CPU just once
    data = cp.asnumpy(weights_gpu)

    W = coo_matrix((data, (row, col)), shape=(n, n)).tocsr()
    return W

def build_mv_laplacian_gpu_fast(mesh, anchor_indices=[]):
    vertices = np.asarray(mesh.vertices)
    adjacency_list = mesh.adjacency_list
    n = len(vertices)

    start = time.time()
    W = compute_mv_weights_gpu(vertices, adjacency_list)
    print("Computing mv weights:", time.time() - start)

    start_time = time.time()

    # Normalize W by row sums (L = I - D⁻¹W)
    W = W.tocsr()
    row_sums = np.array(W.sum(axis=1)).flatten()
    row_inv = np.reciprocal(row_sums, where=row_sums > 1e-8)

    D_inv = diags(row_inv)
    L = identity(n, format='csr') - D_inv @ W
    print("Laplacian build time (vectorized):", time.time() - start_time)

    start = time.time()
    if len(anchor_indices) > 0:
        anchor_rows = lil_matrix((len(anchor_indices), n))
        for row_offset, ki in enumerate(anchor_indices):
            anchor_rows[row_offset, ki] = 1
        L_ext = vstack([L, anchor_rows]).tocsr()
    else:
        L_ext = L
    print("vstack method:", time.time() - start)
    return L_ext



def compute_delta_trajectories(L_ext, S):
    """
    Compute delta trajectory matrix D = L* @ S
    L_ext: (n+l) x n sparse matrix
    S: n x m matrix
    """
    return L_ext @ S  # Result is (n+l) x m

def solve_sparse_least_squares_cg(L_star_gpu, D_hat_gpu, maxiter=500, tol=1e-6):
    A_T = L_star_gpu.transpose()
    AtA = A_T @ L_star_gpu
    AtB = A_T @ D_hat_gpu

    num_cols = AtB.shape[1]
    n = AtA.shape[0]
    S_recon_gpu = cp.zeros((n, num_cols), dtype=cp.float32)

    for i in range(num_cols):
        b = AtB[:, i]
        x, info = cg(AtA, b, tol=tol, maxiter=maxiter)
        if info != 0:
            print(f"CG did not converge on column {i}, info: {info}")
        S_recon_gpu[:, i] = x

    return S_recon_gpu

def compute_D1_psnr(original_mesh, decoded_mesh):
    original_vertices = np.array(original_mesh.vertices)
    decoded_vertices = np.array(decoded_mesh.vertices)

    pcd_original = o3d.geometry.PointCloud()
    pcd_original.points = o3d.utility.Vector3dVector(original_vertices)

    pcd_decoded = o3d.geometry.PointCloud()
    pcd_decoded.points = o3d.utility.Vector3dVector(decoded_vertices)
    pcd_tree = o3d.geometry.KDTreeFlann(pcd_decoded)

    MSE = 0
    for i in range(0, len(original_vertices)):
        [k, index, _] = pcd_tree.search_knn_vector_3d(original_vertices[i], 1)
        MSE += np.square(np.linalg.norm(original_vertices[i] - decoded_vertices[index]))
    MSE = MSE / len(original_vertices)
    aabb = pcd_original.get_axis_aligned_bounding_box()
    min_bound = aabb.get_min_bound()

    max_bound = aabb.get_max_bound()

    signal_peak = np.linalg.norm(max_bound - min_bound)
    psnr = 20 * np.log10(signal_peak) - 10 * np.log10(MSE)
    return psnr


def compute_D2_psnr(original_mesh, decoded_mesh):
    decoded_mesh.compute_vertex_normals()

    original_vertices = np.asarray(original_mesh.vertices)
    decoded_vertices = np.asarray(decoded_mesh.vertices)
    decoded_normals = np.asarray(decoded_mesh.vertex_normals)

    pcd_decoded = o3d.geometry.PointCloud()
    pcd_decoded.points = o3d.utility.Vector3dVector(decoded_vertices)
    pcd_decoded.normals = o3d.utility.Vector3dVector(decoded_normals)
    pcd_tree = o3d.geometry.KDTreeFlann(pcd_decoded)

    indices = np.array([pcd_tree.search_knn_vector_3d(v, 1)[1][0] for v in original_vertices])

    diff = original_vertices - decoded_vertices[indices]
    MSE = np.mean(np.sum(diff * decoded_normals[indices], axis=1) ** 2)

    min_bound, max_bound = original_mesh.get_min_bound(), original_mesh.get_max_bound()
    signal_peak = np.linalg.norm(max_bound - min_bound)

    psnr = 20 * np.log10(signal_peak) - 10 * np.log10(MSE)

    return psnr


def compute_D2_psnr_test(original_mesh, decoded_mesh, show_plot=True):
    # Extract vertices and triangles for signed distance computation
    original_vertices = np.asarray(original_mesh.vertices)
    decoded_vertices = np.asarray(decoded_mesh.vertices)
    decoded_faces = np.asarray(decoded_mesh.triangles)

    # Compute signed distances from original vertices to decoded mesh surface
    sdf, _, _ = pcu.signed_distance_to_mesh(original_vertices, decoded_vertices, decoded_faces)

    # Use absolute distance as unsigned distance
    dists = np.abs(sdf)

    MSE = np.mean(dists ** 2)

    min_bound, max_bound = original_mesh.get_min_bound(), original_mesh.get_max_bound()
    signal_peak = np.linalg.norm(max_bound - min_bound)

    psnr = 20 * np.log10(signal_peak) - 10 * np.log10(MSE)

    # Colorize original mesh with per-vertex errors
    colors = plt.get_cmap("jet")((dists - dists.min()) / (dists.ptp() + 1e-8))[:, :3]
    colored_mesh = o3d.geometry.TriangleMesh()
    colored_mesh.vertices = o3d.utility.Vector3dVector(original_vertices)
    colored_mesh.triangles = original_mesh.triangles
    colored_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

    # Show the mesh and error histogram if requested
    if show_plot:
        o3d.visualization.draw_geometries([colored_mesh], window_name="Per-vertex Error")

        plt.figure(figsize=(6, 4))
        plt.hist(dists, bins=50, color='blue', edgecolor='black')
        plt.title("Per-vertex Distance Histogram")
        plt.xlabel("Distance (error)")
        plt.ylabel("Count")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    return psnr


def compute_MSE_RMSE(original_mesh, decoded_mesh):
    original_vertices = np.array(original_mesh.vertices)

    decoded_vertices = np.array(decoded_mesh.vertices)

    pcd_original = o3d.geometry.PointCloud()
    pcd_original.points = o3d.utility.Vector3dVector(original_vertices)

    pcd_decoded = o3d.geometry.PointCloud()
    pcd_decoded.points = o3d.utility.Vector3dVector(decoded_vertices)
    pcd_tree = o3d.geometry.KDTreeFlann(pcd_decoded)

    MSE = 0
    for i in range(0, len(original_vertices)):
        [k, index, _] = pcd_tree.search_knn_vector_3d(original_vertices[i], 1)
        MSE += np.square(np.linalg.norm(original_vertices[i] - decoded_vertices[index]))
    MSE = MSE / len(original_vertices)
    RMSE = np.sqrt(MSE)

    return np.log10(MSE), np.log10(RMSE)

def compute_Hausdorff(original_mesh, decoded_mesh):
    original_vertices = np.array(original_mesh.vertices)
    decoded_vertices = np.array(decoded_mesh.vertices)
    hausdorff = directed_hausdorff(original_vertices, decoded_vertices)
    return hausdorff[0] * 1e4

def calculate_bitrate(file_size, duration):
    return file_size * 8 / duration

def subdivide_surface_fitting(decimated_mesh, target_mesh, iterations=1):
    subdivided_mesh = o3d.geometry.TriangleMesh.subdivide_midpoint(decimated_mesh, number_of_iterations=iterations)
    #print(subdivided_mesh)
    subdivided_mesh.compute_vertex_normals()

    pcd_target = o3d.geometry.PointCloud()
    pcd_target.points = o3d.utility.Vector3dVector(target_mesh.vertices)
    pcd_tree = o3d.geometry.KDTreeFlann(pcd_target)
    subdivided_vertices = np.array(subdivided_mesh.vertices)
    target_vertices = np.array(target_mesh.vertices)
    fitting_vertices = deepcopy(subdivided_vertices)

    for i in range(0, len(subdivided_vertices)):
        [k, index, _] = pcd_tree.search_knn_vector_3d(subdivided_vertices[i], 1)
        fitting_vertices[i] = target_vertices[np.asarray(index)]

    subdivided_mesh.vertices = o3d.utility.Vector3dVector(fitting_vertices)
    return subdivided_mesh


def read_triangle_mesh_with_trimesh(avatar_name, enable_post_processing=False):
    # EDIT: next 4 lines replace to maintain order even in case of degenerate and non referenced
    # scene_patch = trimesh.load(avatar_name,process=enable_post_processing)
    if enable_post_processing:
        scene_patch = trimesh.load(avatar_name, process=True)
    else:
        scene_patch = trimesh.load(avatar_name, process=False, maintain_order=True)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(scene_patch.vertices),
        o3d.utility.Vector3iVector(scene_patch.faces)
    )
    if scene_patch.vertex_normals.size:
        mesh.vertex_normals = o3d.utility.Vector3dVector(scene_patch.vertex_normals.copy())
    if scene_patch.visual.defined:
        # either texture or vertex colors if no uvs present.
        if scene_patch.visual.kind == 'vertex':
            mesh.vertex_colors = o3d.utility.Vector3dVector(
                scene_patch.visual.vertex_colors[:, :3] / 255)  # no alpha channel support
        elif scene_patch.visual.kind == 'texture':
            uv = scene_patch.visual.uv
            if uv.shape[0] == scene_patch.vertices.shape[0]:
                mesh.triangle_uvs = o3d.utility.Vector2dVector(uv[scene_patch.faces.flatten()])
            elif uv.shape[0] != scene_patch.faces.shape[0] * 3:
                assert False
            else:
                mesh.triangle_uvs = o3d.utility.Vector2dVector(uv)
                if scene_patch.visual.material is not None and scene_patch.visual.material.image is not None:
                    if scene_patch.visual.material.image.mode == 'RGB':
                        mesh.textures = [o3d.geometry.Image(np.asarray(scene_patch.visual.material.image))]
                    else:
                        assert False
        else:
            assert False
    return mesh


def render_mesh(mesh, width=512, height=512, camera_params=None):
    """
    Render a mesh to produce a normal map (via vertex colors) and depth image.

    Args:
        mesh (o3d.geometry.TriangleMesh): Input mesh.
        width (int): Render width.
        height (int): Render height.
        camera_params (o3d.camera.PinholeCameraParameters): Camera parameters.

    Returns:
        tuple: (normal_img, depth_img, depth_range) - Normal map (RGB), depth image, and depth range.
    """
    # Create a copy of the mesh to avoid modifying the original
    mesh_copy = o3d.geometry.TriangleMesh(mesh)

    # Ensure mesh has vertex normals
    if not mesh_copy.has_vertex_normals():
        mesh_copy.compute_vertex_normals()

    # Convert normals to RGB colors (normal map)
    normals = np.asarray(mesh_copy.vertex_normals)
    # Map normals from [-1, 1] to [0, 1] for RGB
    normal_colors = (normals + 1) / 2
    mesh_copy.vertex_colors = o3d.utility.Vector3dVector(normal_colors)

    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)
    vis.add_geometry(mesh_copy)

    # Set render options
    render_option = vis.get_render_option()
    render_option.mesh_show_back_face = True
    render_option.light_on = False  # Disable lighting to show pure normal colors

    if camera_params:
        ctr = vis.get_view_control()
        ctr.convert_from_pinhole_camera_parameters(camera_params, allow_arbitrary=True)

    vis.poll_events()
    vis.update_renderer()

    # Render depth
    depth_img = np.asarray(vis.capture_depth_float_buffer(do_render=True))
    depth_min, depth_max = depth_img.min(), depth_img.max()
    if depth_max > depth_min:  # Avoid division by zero
        depth_img = (depth_img - depth_min) / (depth_max - depth_min) * 255
    else:
        depth_img = np.zeros_like(depth_img)
    depth_img = depth_img.astype(np.uint8)

    # Render normal map (via vertex colors)
    normal_img = np.asarray(vis.capture_screen_float_buffer(do_render=True))
    normal_img = (normal_img * 255).astype(np.uint8)  # Convert to uint8 RGB

    vis.destroy_window()
    return normal_img, depth_img, (depth_min, depth_max)

def select_viewpoints(mesh, gt_mesh, num_views=4):
    """
    Interactively select viewpoints for rendering.

    Args:
        mesh (o3d.geometry.TriangleMesh): Mesh to visualize.
        gt_mesh (o3d.geometry.TriangleMesh): Ground truth mesh.
        num_views (int): Number of viewpoints to select.

    Returns:
        list: List of PinholeCameraParameters for selected viewpoints.
    """
    viewpoints = []
    print(f"Select {num_views} viewpoints. Adjust the view, press 'Q' to close the window, then choose to save via console.")

    for i in range(num_views * 2):  # Allow extra attempts
        vis = o3d.visualization.Visualizer()
        vis.create_window()
        vis.add_geometry(mesh)
        vis.add_geometry(gt_mesh)
        vis.run()

        # Get current view parameters
        param = vis.get_view_control().convert_to_pinhole_camera_parameters()
        vis.destroy_window()

        # Prompt user to save viewpoint
        response = input(f"Save viewpoint {len(viewpoints)+1}? (y/n): ").strip().lower()
        if response == 'y':
            # Check if viewpoint is unique
            is_unique = True
            for existing_param in viewpoints:
                if np.allclose(param.extrinsic, existing_param.extrinsic, atol=1e-3):
                    print("Viewpoint is too similar to a previous one. Please select a different view.")
                    is_unique = False
                    break
            if is_unique:
                viewpoints.append(param)
                print(f"Viewpoint {len(viewpoints)} saved. Extrinsic: {param.extrinsic}")
        else:
            print(f"Viewpoint skipped. Select another.")

        if len(viewpoints) >= num_views:
            break

    if len(viewpoints) < num_views:
        print(f"Warning: Only {len(viewpoints)} viewpoints saved. Proceeding with available views.")

    return viewpoints[:num_views]

def compute_ssim(img1, img2, multichannel=False):
    """
    Compute SSIM between two images.

    Args:
        img1 (np.ndarray): First image.
        img2 (np.ndarray): Second image.
        multichannel (bool): True for RGB images, False for grayscale.

    Returns:
        float: SSIM score.
    """
    if multichannel:
        score = ssim(img1, img2, channel_axis=2, data_range=255)
    else:
        score = ssim(img1, img2, data_range=255)
    return score

def compute_psnr(img1, img2):
    """
    Compute PSNR between two images.

    Args:
        img1 (np.ndarray): First image.
        img2 (np.ndarray): Second image.

    Returns:
        float: PSNR score.
    """
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr

def evaluate_meshes(gt_mesh, recon_mesh, viewpoints, output_dir="renderings"):
    """
    Evaluate two meshes by rendering normal maps and depth images from multiple viewpoints
    and computing SSIM and PSNR scores.

    Args:
        gt_mesh (o3d.geometry.TriangleMesh): Ground truth mesh.
        recon_mesh (o3d.geometry.TriangleMesh): Reconstructed mesh.
        viewpoints (list): List of PinholeCameraParameters.
        output_dir (str): Directory to save rendered images.

    Returns:
        tuple: (avg_ssim_depth, avg_ssim_normal) - Average SSIM for depth and normal map images.
    """
    # Ensure meshes have vertex normals
    if not gt_mesh.has_vertex_normals():
        gt_mesh.compute_vertex_normals()
    if not recon_mesh.has_vertex_normals():
        recon_mesh.compute_vertex_normals()

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    ssim_scores_depth = []
    ssim_scores_normal = []

    # Render and compare for each viewpoint
    for i, view in enumerate(viewpoints):
        # Render both meshes (normal map and depth)
        gt_normal, gt_depth, gt_depth_range = render_mesh(gt_mesh, width=1920, height=1080, camera_params=view)
        recon_normal, recon_depth, recon_depth_range = render_mesh(recon_mesh, width=1920, height=1080, camera_params=view)

        # Debug: Print image shapes and ranges
        print(f"View {i+1} - GT Normal Shape: {gt_normal.shape}, GT Depth Shape: {gt_depth.shape}, GT Depth Range: {gt_depth_range}")
        print(f"View {i+1} - Recon Normal Shape: {recon_normal.shape}, Recon Depth Shape: {recon_depth.shape}, Recon Depth Range: {recon_depth_range}")
        print(f"View {i+1} - GT Normal Mean (R,G,B): {np.mean(gt_normal, axis=(0,1))}")
        print(f"View {i+1} - Recon Normal Mean (R,G,B): {np.mean(recon_normal, axis=(0,1))}")

        # Save renderings
        cv2.imwrite(os.path.join(output_dir, f"gt_view_{i}_normal.png"), cv2.cvtColor(gt_normal, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(output_dir, f"recon_view_{i}_normal.png"), cv2.cvtColor(recon_normal, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(output_dir, f"gt_view_{i}_depth.png"), gt_depth)
        cv2.imwrite(os.path.join(output_dir, f"recon_view_{i}_depth.png"), recon_depth)

        # Save debug difference image (normal map)
        normal_diff = np.abs(gt_normal.astype(float) - recon_normal.astype(float))
        normal_diff = (normal_diff / normal_diff.max() * 255).astype(np.uint8) if normal_diff.max() > 0 else normal_diff.astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, f"view_{i}_normal_diff.png"), cv2.cvtColor(normal_diff, cv2.COLOR_RGB2BGR))

        # Compute SSIM for depth and normal maps
        score_depth = compute_ssim(gt_depth, recon_depth, multichannel=False)
        score_normal = compute_ssim(gt_normal, recon_normal, multichannel=True)
        ssim_scores_depth.append(score_depth)
        ssim_scores_normal.append(score_normal)
        print(f"View {i+1} - Depth SSIM: {score_depth:.4f}, Normal SSIM: {score_normal:.4f}")

        # Compute PSNR for completeness
        psnr_depth = compute_psnr(gt_depth, recon_depth)
        psnr_normal = compute_psnr(gt_normal, recon_normal)
        print(f"View {i+1} - Depth PSNR: {psnr_depth:.4f}, Normal PSNR: {psnr_normal:.4f}")

    # Compute average SSIM
    avg_ssim_depth = np.mean(ssim_scores_depth) if ssim_scores_depth else 0
    avg_ssim_normal = np.mean(ssim_scores_normal) if ssim_scores_normal else 0
    print(f"Average Depth SSIM: {avg_ssim_depth:.4f}")
    print(f"Average Normal SSIM: {avg_ssim_normal:.4f}")

    return avg_ssim_depth, avg_ssim_normal
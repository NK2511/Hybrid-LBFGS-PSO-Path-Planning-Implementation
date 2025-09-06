import numpy as np
from pyswarm import pso
from scipy.spatial.transform import Rotation as R

# Compute the position of the end effector given joint angles
def calculate_end_effector_position(link_vectors, axes, thetas):
    """Calculate the end effector position for n links."""
    current_position = np.array([0.0, 0.0, 0.0])
    current_rotation = R.identity()
    positions = [current_position.copy()]  # Store positions of each joint

    for i in range(len(link_vectors)):
        # Check if the axis is a zero vector
        if np.allclose(axes[i], [0, 0, 0]):
            # If axis is zero, no rotation, use identity
            rotation_matrix = R.identity()
        else:
            # Otherwise, calculate rotation as before
            rotation_matrix = R.from_rotvec(np.array(axes[i]) * thetas[i])
        
        current_rotation = current_rotation * rotation_matrix
        current_position += current_rotation.apply(np.array(link_vectors[i]))
        positions.append(current_position.copy()) #store the  positions

    return positions

# Objective function for optimization
def objective_function(thetas, link_vectors, axes, target_position):
    end_effector_position = calculate_end_effector_position(link_vectors, axes, thetas)[-1]
    return np.linalg.norm(end_effector_position - target_position)



# Inverse Kinematics Solver
def iKin(link_vectors, axes, target_position, num_solutions=10):
    lb = [-np.pi] * len(link_vectors)
    ub = [np.pi] * len(link_vectors)
    solutions = []

    while len(solutions) < num_solutions:
        thetas, _ = pso(objective_function, lb, ub,
                        args=(link_vectors, axes, target_position),
                        swarmsize=30, maxiter=100, debug=False)


        is_unique = True
        for s in solutions:
            if np.linalg.norm(thetas - s['angles_rad']) < 1e-2:
                is_unique = False
                break

        if is_unique:
            end_effector_pos = calculate_end_effector_position(link_vectors, axes, thetas)[-1]
            error = np.linalg.norm(end_effector_pos - target_position)
            solution = {
                'angles_deg': np.round(np.degrees(thetas), 2).tolist(),
                'angles_rad': thetas,
                'end_effector_position': np.round(end_effector_pos, 4).tolist(),
                'error': round(error, 6)
            }
            solutions.append(solution)

    return solutions

link_vectors = [[0, 1, 0], [0, 1, 1], [0, 1, 2], [0, 1, 0], [0, 1, 1],
                [0, 1, 2], [0, 1, 2], [0, 1, 0], [0, 1, 1], [0, 1, 2]]
axes = [[1, 1, 0], [1, 0, 0], [1, 0, 0], [1, 1, 0], [1, 2, 0],
        [1, 0, 0], [1, 1, 0], [1, 3, 0], [1, 0, 0], [1, 2, 0]]
target_position = np.array([2, 0, -1])

solutions = iKin(link_vectors, axes, target_position, num_solutions=10)

for i, sol in enumerate(solutions):
    print(f"Solution {i+1}:")
    print("  Joint Angles (deg):", sol['angles_deg'])
    print("  End Effector Position:", sol['end_effector_position'])
    print("  Error from Target:", sol['error'])
    print()




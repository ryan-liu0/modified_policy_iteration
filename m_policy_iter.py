import numpy as np
import timeit
import matplotlib.pyplot as plt

# ---- Functions ---- 
def create_transition_space(S, A, rows, cols):
    '''
    Inputs:
        S - States
        A - Actions
    Output:
        A 3rd rank tensor describing the probability to transition from 
        state s to s' with action a, indexed as [s, s', a]
    Description:
        Uses the Russell and Norvig's grid problem to find the transition spaces
        STARTS FROM TOP LEFT for (0, 0)
    '''
    n = len(S)
    m = len(A)
    T = np.zeros((n, n, m))
    
    for s in range(n):
        # Up, right, down, left
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        
        for i, (xd, yd) in enumerate(directions):
            # Shifts from 1 indexed to 0 indexed
            x = (s % cols)
            y = (s // cols)
            
            nx, ny = x + xd, y + yd
            # Primary direction
            if nx >=0 and nx < cols and ny >=0 and ny < rows and not (nx == 1 and ny == 1):
                T[s, (nx + ny * cols), i] += 0.8
            else:
                T[s, s, i] += 0.8
            
            # Slip directions
            left_shift = directions[(i-1) % 4]
            right_shift = directions[(i+1) % 4] 
            
            for nxd, nyd in [left_shift, right_shift]:
                nx, ny = x + nxd, y + nyd
                if nx >=0 and nx < cols and ny >=0 and ny < rows and not (nx == 1 and ny == 1):
                    T[s, (nx + ny * cols), i] += 0.1
                else:
                    T[s, s, i] += 0.1
    
    return T
    
def get_reward(s):
    '''
    Reward function for the Russell and Norvig grid world
    '''    
    if s == 3:  # 3, 0
        return 1.0
    elif s == 7:  # 3, 1
        return -1.0
    else:
        return 0 # no living cost

def get_greedy_policy(U, S, A, T, gamma=0.9):
    '''
    Returns the greedy policy for a given value function U
    '''
    n_states = len(S)
    n_actions = len(A)
    policy = np.zeros(n_states, dtype=int)
    
    for s in range(n_states):
        best_action = 0
        best_value = float('-inf')
        
        for a in range(n_actions):
            expected_value = get_reward(s)
            
            for s_prime in range(n_states):
                expected_value += gamma * T[s, s_prime, a] * U[s_prime]
            
            if expected_value > best_value:
                best_value = expected_value
                best_action = a
        
        policy[s] = best_action
    
    return policy


def modified_policy_iterations(U, S, A, eps, rows, cols, k, max_iterations, gamma=0.9):
    '''
    Inputs:
        U - Initial value function
        S - State space
        A - Action space
        eps - Convergence criteria
        rows, cols - Grid dimensions
        k - Number of policy evaluation steps
        gamma - Discount factor
        max_iterations - Maximum number of outer iterations
    Returns:
        U^* - the modified value function
        policy - the final policy
        iterations - number of iterations performed
        avg - average time per iteration
    Description:
        Uses Modified Policy Iteration to find optimal value function
        1. Pick a value function U
        2. Let πU be the greedy policy for that value function
        3. Repeat k times: policy evaluation step
        4. Check convergence, repeat from step 2 if needed
    '''
    T = create_transition_space(S, A, rows, cols)
    n_states = len(S)
    
    U_current = U.copy()
    times = []
    for iteration in range(max_iterations):
        start = timeit.default_timer()
        U_prev = U_current.copy()
        
        # Get greedy policy for current value function
        policy = get_greedy_policy(U_current, S, A, T, gamma)
        
        
        for _ in range(k):
            U_new = np.zeros(n_states)
            
            for s in range(n_states):
                # Step 3.1 updating the U
                action = policy[s]
                reward = get_reward(s)
                
                expected_future = 0.0
                for s_prime in range(n_states):
                    expected_future += T[s, s_prime, action] * U_current[s_prime]
                
                U_new[s] = reward + gamma * expected_future
            
            # Step 3.2: U := U'
            U_current = U_new.copy()
        
        # Step 4: Check convergence
        max_diff = np.max(np.abs(U_current - U_prev))
        if max_diff < eps:
            print(f"Converged after {iteration + 1} iterations")
            break
        stop = timeit.default_timer()
        times.append(stop - start)
        
    else:
        print(f"Did not converge after {max_iterations} iterations")
    
    policy = get_greedy_policy(U_current, S, A, T, gamma)
    
    return U_current, policy, iteration + 1, np.average(times)


if __name__ == "__main__":
    # ---- STATE AND ACTION SPACES ----
    states = np.arange((12))
    actions = ['U', 'R', 'D', 'L']
    rows = 3
    cols = 4

    # Initialize value function
    U_initial = np.full(12, 0)
    
    k_check = range(1, 51)
    overall = []
    avgs = []
    iters = []
    
    for k in k_check:
        start = timeit.default_timer()
        U_optimal, optimal_policy, iterations, avg = modified_policy_iterations(
            U_initial, states, actions, eps=1e-6, rows=rows, cols=cols, k=k, max_iterations=150
        )
        stop = timeit.default_timer()
        print(f"Total time for k={k}: ", stop-start)
        
        overall.append((k, stop - start))
        avgs.append((k, avg))
        iters.append((k, iterations))
        
    plt.scatter(*zip(*overall))
    plt.title('Running Time Until Convergence')
    plt.xlabel('k')
    plt.ylabel('Running Time (s)')
    plt.savefig("figures/time_to_convergence.png") 
    plt.show()
    
    plt.scatter(*zip(*avgs))
    plt.title('Average Running Time Per Iteration')
    plt.xlabel('k')
    plt.ylabel('Avg Running Time (s)')
    plt.savefig("figures/avg_time_per_iter.png") 
    plt.show()
    
    plt.scatter(*zip(*iters))
    plt.title('Number of Iterations Until Convergence')
    plt.xlabel('k')
    plt.ylabel('Iterations')
    plt.savefig("figures/iters_to_convergence.png") 
    plt.show()
    
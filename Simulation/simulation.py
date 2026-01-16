# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from scipy.integrate import solve_ivp

# def generate_balanced_dynamic_data():
#     """
#     Generates a dataset of 'Episodes' containing transitions from Healthy -> Faulty.
#     Includes variability in Load, Phase, Noise, and Fault Severity.
    
#     BALANCING LOGIC:
#     - Removes dedicated 'No fault' episodes (pre-onset data covers this).
#     - Mixes 'Transition' episodes (starts healthy) with 'Instant' episodes (starts faulty).
#     - Increases episode count to ensure ~11,000 rows per FAULT class.
#     """
    
#     # --- 1. Base Physics Parameters ---
#     R_base = 2.8        
#     L_base = 0.0032     
#     V_peak_base = 1.02  
#     freq = 50           
#     w = 2 * np.pi * freq
#     fs = 0.002          # 500 Hz
    
#     # Episode Config
#     episode_duration = 0.5 # 250 samples
#     samples_per_episode = int(episode_duration / fs)
    
#     # Target: ~11,500 rows per Fault Class
#     # Avg Fault Duration per episode: ~0.3s (Transition) to 0.5s (Instant) -> Avg 0.35s
#     # Samples per fault: 0.35 / 0.002 = 175 samples
#     # Episodes needed: 11500 / 175 = ~65 episodes per class
#     episodes_per_class = 70 
    
#     fault_types = [
#         "single phase fault", "overvoltage fault", "undervoltage fault", 
#         "windingshort fault", "winding break fault"
#     ]
    
#     dataset_segments = []
    
#     print(f"Generating balanced dynamic dataset...")

#     # --- 2. ODE Solver ---
#     def circuit_odes(t, I, R_vals, V_scale, phase_offset):
#         Ir, Iy, Ib = I
#         theta = w * t + phase_offset
#         Va = V_scale * V_peak_base * np.sin(theta)
#         Vb = V_scale * V_peak_base * np.sin(theta - 2*np.pi/3)
#         Vc = V_scale * V_peak_base * np.sin(theta + 2*np.pi/3)
#         return [(Va - Ir*R_vals[0])/L_base, (Vb - Iy*R_vals[1])/L_base, (Vc - Ib*R_vals[2])/L_base]

#     # --- 3. Simulation Loop ---
#     for scenario in fault_types:
#         print(f"  > Simulating: {scenario}")
        
#         for _ in range(episodes_per_class):
#             # A. Randomize Conditions
#             load_factor = np.random.uniform(0.85, 1.15)
#             phase_offset = np.random.uniform(0, 2*np.pi)
#             noise_std = np.random.uniform(0.0005, 0.002)
            
#             # B. Define Transition vs Instant
#             # 30% Chance of Instant Fault (Start at 0), 70% Transition
#             if np.random.random() < 0.30:
#                 onset_time = 0.0
#             else:
#                 onset_time = np.random.uniform(0.05, 0.35) # Earlier onset to get more fault data
            
#             # C. Define Severity
#             R_healthy = np.array([R_base, R_base, R_base])
#             R_faulty = R_healthy.copy()
#             V_scale = load_factor
#             hard_zero = False
            
#             if scenario == "overvoltage fault":
#                 V_scale *= np.random.uniform(1.2, 1.4)
#             elif scenario == "undervoltage fault":
#                 V_scale *= np.random.uniform(0.4, 0.7)
#             elif scenario == "single phase fault":
#                 hard_zero = True
#             elif scenario == "windingshort fault":
#                 R_faulty[0] = R_base * np.random.uniform(0.05, 0.20)
#             elif scenario == "winding break fault":
#                 R_faulty[0] = R_base * np.random.uniform(50.0, 500.0)

#             # D. Run Simulation
#             t_eval = np.arange(0, episode_duration, fs)
            
#             # Pre-Onset (Healthy)
#             t_pre = t_eval[t_eval < onset_time]
#             if len(t_pre) > 0:
#                 sol_pre = solve_ivp(circuit_odes, [0, t_pre[-1]], [0,0,0], 
#                                    args=(R_healthy, load_factor, phase_offset), t_eval=t_pre)
#                 I_pre = sol_pre.y
#                 last_state = I_pre[:, -1]
#             else:
#                 I_pre = np.empty((3,0))
#                 last_state = [0,0,0]

#             # Post-Onset (Faulty)
#             t_post = t_eval[t_eval >= onset_time]
#             if len(t_post) > 0:
#                 sol_post = solve_ivp(circuit_odes, [t_post[0], t_post[-1]], last_state,
#                                     args=(R_faulty, V_scale, phase_offset), t_eval=t_post)
#                 I_post = sol_post.y
#             else:
#                 I_post = np.empty((3,0))

#             # Combine
#             Ir = np.hstack([I_pre[0], I_post[0]]) if len(t_pre) > 0 else I_post[0]
#             Iy = np.hstack([I_pre[1], I_post[1]]) if len(t_pre) > 0 else I_post[1]
#             Ib = np.hstack([I_pre[2], I_post[2]]) if len(t_pre) > 0 else I_post[2]
            
#             # E. Post-Processing
#             # 1. Hard Zero Logic
#             if hard_zero:
#                 mask = t_eval >= onset_time
#                 Ir[mask] = 0.0
            
#             # 2. Add Noise
#             Ir += np.random.normal(0, noise_std, len(Ir))
#             Iy += np.random.normal(0, noise_std, len(Iy))
#             Ib += np.random.normal(0, noise_std, len(Ib))
            
#             # 3. Re-Clean Hard Zero
#             if hard_zero:
#                 mask = t_eval >= onset_time
#                 Ir[mask] = 0.0
                
#             # 4. Labeling
#             labels = np.where(t_eval >= onset_time, scenario, "No fault")
            
#             df_ep = pd.DataFrame({
#                 'Time': t_eval + (len(dataset_segments) * episode_duration),
#                 'Ir': Ir, 'Iy': Iy, 'Ib': Ib,
#                 'Fault': labels
#             })
#             dataset_segments.append(df_ep)

#     # --- 4. Final Export ---
#     final_df = pd.concat(dataset_segments, ignore_index=True)
    
#     # OPTIONAL: Downsample 'No fault' if strictly necessary
#     # But usually, keeping the transitions intact is better. 
#     # Current logic will result in Faults ~12k each, No Fault ~25k. 
#     # This is a healthy 2:1 ratio for transition learning.
    
#     print("Class Counts:")
#     print(final_df['Fault'].value_counts())
#     final_df.to_csv("3_phase_different_faults_simulation.csv", index=False)

# if __name__ == "__main__":
#     generate_balanced_dynamic_data()


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import os

def generate_balanced_dynamic_data():
    """
    Generates a dataset of 'Episodes' containing transitions from Healthy -> Faulty.
    Includes variability in Load, Phase, Noise, and Fault Severity.
    Saves plots of the first episode of each fault type to disk.
    """
    
    # Create directory for plots
    plot_dir = "fault_plots"
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)

    # --- 1. Base Physics Parameters ---
    R_base = 2.8         
    L_base = 0.0032      
    V_peak_base = 1.02   
    freq = 50            
    w = 2 * np.pi * freq
    fs = 0.002           # 500 Hz
    
    episode_duration = 0.5 
    episodes_per_class = 70 
    
    fault_types = [
        "single phase fault", "overvoltage fault", "undervoltage fault", 
        "windingshort fault", "winding break fault"
    ]
    
    dataset_segments = []
    
    print(f"Generating balanced dynamic dataset...")

    # --- 2. ODE Solver ---
    def circuit_odes(t, I, R_vals, V_scale, phase_offset):
        Ir, Iy, Ib = I
        theta = w * t + phase_offset
        Va = V_scale * V_peak_base * np.sin(theta)
        Vb = V_scale * V_peak_base * np.sin(theta - 2*np.pi/3)
        Vc = V_scale * V_peak_base * np.sin(theta + 2*np.pi/3)
        return [(Va - Ir*R_vals[0])/L_base, (Vb - Iy*R_vals[1])/L_base, (Vc - Ib*R_vals[2])/L_base]

    # --- 3. Simulation Loop ---
    for scenario in fault_types:
        print(f"  > Simulating: {scenario}")
        
        for ep_idx in range(episodes_per_class):
            # A. Randomize Conditions
            load_factor = np.random.uniform(0.85, 1.15)
            phase_offset = np.random.uniform(0, 2*np.pi)
            noise_std = np.random.uniform(0.0005, 0.002)
            
            # B. Define Transition vs Instant
            if np.random.random() < 0.30:
                onset_time = 0.0
            else:
                onset_time = np.random.uniform(0.05, 0.35) 
            
            # C. Define Severity
            R_healthy = np.array([R_base, R_base, R_base])
            R_faulty = R_healthy.copy()
            V_scale = load_factor
            hard_zero = False
            
            if scenario == "overvoltage fault":
                V_scale *= np.random.uniform(1.2, 1.4)
            elif scenario == "undervoltage fault":
                V_scale *= np.random.uniform(0.4, 0.7)
            elif scenario == "single phase fault":
                hard_zero = True
            elif scenario == "windingshort fault":
                R_faulty[0] = R_base * np.random.uniform(0.05, 0.20)
            elif scenario == "winding break fault":
                R_faulty[0] = R_base * np.random.uniform(50.0, 500.0)

            # D. Run Simulation
            t_eval = np.arange(0, episode_duration, fs)
            
            t_pre = t_eval[t_eval < onset_time]
            if len(t_pre) > 0:
                sol_pre = solve_ivp(circuit_odes, [0, t_pre[-1]], [0,0,0], 
                                    args=(R_healthy, load_factor, phase_offset), t_eval=t_pre)
                I_pre = sol_pre.y
                last_state = I_pre[:, -1]
            else:
                I_pre = np.empty((3,0))
                last_state = [0,0,0]

            t_post = t_eval[t_eval >= onset_time]
            if len(t_post) > 0:
                sol_post = solve_ivp(circuit_odes, [t_post[0], t_post[-1]], last_state,
                                    args=(R_faulty, V_scale, phase_offset), t_eval=t_post)
                I_post = sol_post.y
            else:
                I_post = np.empty((3,0))

            # Combine
            Ir = np.hstack([I_pre[0], I_post[0]]) if len(t_pre) > 0 else I_post[0]
            Iy = np.hstack([I_pre[1], I_post[1]]) if len(t_pre) > 0 else I_post[1]
            Ib = np.hstack([I_pre[2], I_post[2]]) if len(t_pre) > 0 else I_post[2]
            
            # E. Post-Processing
            if hard_zero:
                mask = t_eval >= onset_time
                Ir[mask] = 0.0
            
            Ir += np.random.normal(0, noise_std, len(Ir))
            Iy += np.random.normal(0, noise_std, len(Iy))
            Ib += np.random.normal(0, noise_std, len(Ib))
            
            if hard_zero:
                mask = t_eval >= onset_time
                Ir[mask] = 0.0
                
            labels = np.where(t_eval >= onset_time, scenario, "No fault")
            
            df_ep = pd.DataFrame({
                'Time': t_eval + (len(dataset_segments) * episode_duration),
                'Ir': Ir, 'Iy': Iy, 'Ib': Ib,
                'Fault': labels
            })
            dataset_segments.append(df_ep)

            # --- PLOTTING LOGIC ---
            # Plot the first episode of each fault type to visualize the transition
            if ep_idx == 0:
                plt.figure(figsize=(10, 5))
                plt.plot(t_eval, Ir, label='Phase R', alpha=0.8)
                plt.plot(t_eval, Iy, label='Phase Y', alpha=0.8)
                plt.plot(t_eval, Ib, label='Phase B', alpha=0.8)
                
                # Highlight the fault onset
                if onset_time > 0:
                    plt.axvline(x=onset_time, color='red', linestyle='--', label='Fault Onset')
                
                plt.title(f"Transition: Healthy -> {scenario}")
                plt.xlabel("Time in Episode (s)")
                plt.ylabel("Current (A)")
                plt.legend(loc='upper right')
                plt.grid(True, which='both', linestyle='--', alpha=0.5)
                
                # Save plot
                plot_filename = os.path.join(plot_dir, f"{scenario.replace(' ', '_')}.png")
                plt.savefig(plot_filename)
                plt.close() # Close to save memory

    # --- 4. Final Export ---
    final_df = pd.concat(dataset_segments, ignore_index=True)
    
    print("\nClass Counts:")
    print(final_df['Fault'].value_counts())
    final_df.to_csv("3_phase_different_faults_simulation2.csv", index=False)
    print(f"\nSimulation complete. CSV saved and plots generated in '{plot_dir}/' folder.")

if __name__ == "__main__":
    generate_balanced_dynamic_data()
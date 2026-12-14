import numpy as np
from scipy.stats.qmc import LatinHypercube
from scipy.optimize import fsolve
import yaml
import os
import matplotlib.pyplot as plt
from datetime import datetime as dt
from copy import deepcopy

rng = np.random.default_rng()

antibiotic_modes = ["constant", "exponential", "linear", "zero_out"]

par_names = ["col_to_inf_risk", "norm_col_prob", "risk_factors", "dem_prob", "house_lmbda",
            "house_trans", "food_acq", "animal_acq", "antibiotics_during_trip", "travel_antibiotic_odds", "per_travel", "trips_lmbda",
            "per_hosp", "hosp_lmbda", "pr_pu_prob", "pr_pu_col_prob", "pr_pu_risk", "infection_probs",
            "start_anti_fracs", "start_col_dist", "num_years"]

full_names = {"col_to_inf_risk": "Risk ratio of developing infection while colonized and on antibiotics",
            "norm_col_prob": "Normalized prob. of increasing colonization status",
            "risk_factors": "Relative risk ratio of increasing colonization for antibiotics",
            "dem_prob": "Prob. of reducing colonization status",
            "house_lmbda": "Parameter for exponential distribution for house size",
            "house_trans": "Transmission prob. between household members",
            "food_acq": "Prob. of colonization by food",
            "animal_acq": "Prob. of colonization by animal contact",
            "per_travel": "Prob. of colonization per trip out of country",
            "travel_antibiotic_odds": "Risk factor for traveling and using antibiotics",
            "trips_lmbda": "Parameter for exponential distribution for trips taken",
            "per_hosp": "Prob. of colonization per hospital trip",
            "hosp_lmbda": "Parameter for exponential distribution for hospital visits",
            "pr_pu_risk": "Risk ratio of taking proton pump inhibitors",
            "pr_pu_prob": "Fraction of population taking proton pump inhibitors",
            "infection_probs": "Prob. of infection for colonization status",
            "start_anti_fracs": "Initial antibiotic prescription prob.",
            "start_col_dist": "Initial colonization status proportions",
            "num_years": "Years in simulation"}

def exp_mgf_help(t, lmbda):
    return lmbda/(lmbda-t)

def poiss_mgf(t, lmbda):
    return np.exp(lmbda*(np.exp(t)-1))

def poiss_mgf_simplify(s,lmbda):
    return np.exp(-s*lmbda)

def matrix_t(y,antibiotic_probs, pars, print_mat=False):
    # load values from the config file
    # we will assume this is handed in as a vector and let something else do the config unpacking
    _, norm_col_prob, risk_factors, dem_prob, house_lmbda, house_trans, food_acq, animal_acq, antibiotics_during_trip, travel_antibiotic_odds, per_travel, trips_lmbda, per_hosp, hosp_lmbda, pr_pu_prob, pr_pu_col_prob, pr_pu_risk = pars

    if len(antibiotic_probs) == len(risk_factors) + 1:
        antibiotics_during_trip = antibiotic_probs[-1]
        antibiotic_probs = antibiotic_probs[:-1]

    # calculated values to be used in the transition matrix
    inverse_proton_pump_factor = (1-pr_pu_prob) + pr_pu_prob/pr_pu_risk  # for interaction between PPIs and antibiotics, expected value of 1/risk factor
    cum_anti_prob = 1-np.prod(1-norm_col_prob*np.array(antibiotic_probs)*np.array(risk_factors))*inverse_proton_pump_factor
    travel_anti_or = (1-antibiotics_during_trip) + antibiotics_during_trip*travel_antibiotic_odds
    mod_per_travel = np.array([travel_anti_or*p/((1-p)+travel_anti_or*p) for p in per_travel])
    travel_prob = 1-np.prod(np.array([poiss_mgf(np.log(1-mod_per_travel[i]), trips_lmbda[i]) for i in range(0, len(mod_per_travel))]))
    house_acq = house_trans*(1-poiss_mgf(np.log(y[0]), house_lmbda))
    proton_pump = norm_col_prob*min(risk_factors)*pr_pu_prob
    stay_ND = ((1-cum_anti_prob)*(1-house_acq)*(1-animal_acq)*(1-food_acq)*(1-travel_prob)*(1-proton_pump)*poiss_mgf(np.log((1-per_hosp)),hosp_lmbda))

    A_t = np.array([
        [stay_ND,dem_prob],
        [(1-stay_ND),1-dem_prob]])

    if print_mat:
        print(A_t)
    return A_t

def par_equilibrium(y0, antibiotic_probs, pars):
    _, norm_col_prob, risk_factors, dem_prob, house_lmbda, house_trans, food_acq, animal_acq, antibiotics_during_trip, travel_antibiotic_odds, per_travel, trips_lmbda, per_hosp, hosp_lmbda, pr_pu_prob, pr_pu_col_prob, pr_pu_risk = pars
    inverse_proton_pump_factor = (1-pr_pu_prob) + pr_pu_prob/pr_pu_risk  # for interaction between PPIs and antibiotics, expected value of 1/risk factor
    cum_anti_prob = 1-np.prod(1-norm_col_prob*np.array(antibiotic_probs)*np.array(risk_factors))*inverse_proton_pump_factor
    travel_anti_or = (1-antibiotics_during_trip) + antibiotics_during_trip*travel_antibiotic_odds
    mod_per_travel = np.array([travel_anti_or*p/((1-p)+travel_anti_or*p) for p in per_travel])
    travel_prob = 1-np.prod(np.array([poiss_mgf(np.log(1-mod_per_travel[i]), trips_lmbda[i]) for i in range(0, len(mod_per_travel))]))
    proton_pump = norm_col_prob*min(risk_factors)*pr_pu_prob
    nd_pref = ((1-cum_anti_prob)*(1-animal_acq)*(1-food_acq)*(1-travel_prob)*(1-proton_pump)*poiss_mgf(np.log((1-per_hosp)),hosp_lmbda))
    eqn_rhs = lambda y: y*(1+dem_prob-nd_pref*(1-house_trans+house_trans*np.exp(-house_lmbda*(1-y)))) - dem_prob
    return fsolve(eqn_rhs, y0)

def possible_parameters(y_star, antibiotic_probs, pars, house_trans_values):
    _, norm_col_prob, risk_factors, _, house_lmbda, _, food_acq, animal_acq, antibiotics_during_trip, travel_antibiotic_odds, per_travel, trips_lmbda, per_hosp, hosp_lmbda, pr_pu_prob, pr_pu_col_prob, pr_pu_risk = pars

    inverse_proton_pump_factor = (1-pr_pu_prob) + pr_pu_prob/pr_pu_risk  # for interaction between PPIs and antibiotics, expected value of 1/risk factor
    cum_anti_prob = 1-np.prod(1-norm_col_prob*np.array(antibiotic_probs)*np.array(risk_factors))*inverse_proton_pump_factor
    travel_anti_or = (1-antibiotics_during_trip) + antibiotics_during_trip*travel_antibiotic_odds
    mod_per_travel = np.array([travel_anti_or*p/((1-p)+travel_anti_or*p) for p in per_travel])
    travel_prob = 1-np.prod(np.array([poiss_mgf(np.log(1-mod_per_travel[i]), trips_lmbda[i]) for i in range(0, len(mod_per_travel))]))
    proton_pump = norm_col_prob*min(risk_factors)*pr_pu_prob
    nd_pref = ((1-cum_anti_prob)*(1-animal_acq)*(1-food_acq)*(1-travel_prob)*(1-proton_pump)*poiss_mgf(np.log((1-per_hosp)),hosp_lmbda))

    results = []
    for h in house_trans_values:
        E = np.exp(-house_lmbda * (1 - y_star))
        A = nd_pref * (1 - h + h * E)
        d = y_star * (1 - A) / (1 - y_star)

        if 0 <= d <= 1 and 0 <= h <= 1:
            results.append((d, h))

    return results

# LLM method, modified by me to include index information
def get_range_info(cfg):
    keys = []
    lows = []
    highs = []

    def visit(value, key, app_idx=""):
        if isinstance(value, list):
            for idx,item in enumerate(value):
                visit(item, key, app_idx=f"_{idx}")
        elif isinstance(value, str):
            parts = value.split("-")
            if len(parts) != 2:
                return

            try:
                low, high = map(float, parts)
            except ValueError:
                return

            keys.append(f"{key}{app_idx}")
            lows.append(low)
            highs.append(high)

    for key, value in cfg.items():
        visit(value, key)

    return keys, lows, highs

def count_ranges(x):
    num_ranges = 0
    y=deepcopy(x)
    if type(y) is list:
        for elem in y:
            num_ranges += count_ranges(elem)
    elif type(y) is str:
        # the element is of the form a-b, choose randomly from this interval
        num_ranges += 1
    
    return num_ranges

def replace_ranges(x, lhs_sample):
    y=deepcopy(x)
    if type(y) is list:
        for i,elem in enumerate(y):
            y[i] = replace_ranges(elem, lhs_sample)
        return y
    elif type(y) is str:
        # the element is of the form a-b, choose randomly from this interval
        r=float(lhs_sample.pop(0))
        a,b = y.split("-")
        a=float(a)
        b=float(b)
        return a+(b-a)*r
    else:
        return y

def run_sens_test(immutable_pars, run_name=None, num_samples=1000, mode="constant", dec_value=0.9, floor_frac=0.0, show_col=True, decay_travel=False):
    if run_name is None:
        datestring=str(dt.now())
        pieces = datestring.split(" ")
        subpieces = pieces[1].split(".")
        run_name = "_".join(pieces[0].split("-"))+"_"+"_".join(subpieces[0].split(":"))+"_"+subpieces[1]
    
    num_ranges = count_ranges(immutable_pars)  # how many ranges must be replaced by latin hypercube sampling
    run_infections = np.zeros((num_samples, 1+immutable_pars[-1]))  # final element is number of years in simulation
    run_colonizations = np.zeros((num_samples, 1+immutable_pars[-1]))  # final element is number of years in simulation
    lhs_samples = LatinHypercube(d=num_ranges).random(n=num_samples)
    sample_outputs = []
    for i in range(0, num_samples):
        temp_pars = replace_ranges(immutable_pars, list(lhs_samples[i]))
        sim_output,_ = run_simulation(temp_pars, plot_results=False, save_results=True, sub_folder=run_name, mode=mode, dec_value=dec_value, floor_frac=floor_frac, decay_travel=decay_travel)
        run_infections[i,:] = sim_output[-1,:]
        run_colonizations[i,:] = sim_output[1,:]
        sample_outputs.append(temp_pars)

    sens_plotting(run_colonizations, run_infections)

def sens_mag_test(immutable_pars_cfg, mode="constant", dec_value=0.9, floor_frac=0.0):
    immutable_pars = [immutable_pars_cfg[x] for x in par_names]
    changed_vars, changed_lows, changed_highs = get_range_info(immutable_pars_cfg)
    num_ranges = count_ranges(immutable_pars)  # how many ranges must be replaced by latin hypercube sampling
    sample_outputs = {}

    for k in range(0, num_ranges):
        low_sample = list(np.ones(num_ranges)*0.5)  # all elements are set to the median value
        high_sample = list(np.ones(num_ranges)*0.5)  # all elements are set to the median value
        low_sample[k] = 0  # we check the low end of the range for the low sample
        high_sample[k] = 1  # high end for the i=high
        var_changed = changed_vars[k]

        # low output
        changed_low = changed_lows[k]
        low_temp_pars = replace_ranges(immutable_pars, low_sample)
        low_sim_output,_ = run_simulation(low_temp_pars, plot_results=False, mode=mode, dec_value=dec_value, floor_frac=floor_frac)
        low_run_infections = low_sim_output[-1,:]
        low_run_colonizations = low_sim_output[1,:]

        # high output
        changed_high = changed_highs[k]
        high_temp_pars = replace_ranges(immutable_pars, high_sample)
        high_sim_output,_ = run_simulation(high_temp_pars, plot_results=False, mode=mode, dec_value=dec_value, floor_frac=floor_frac)
        high_run_infections = high_sim_output[-1,:]
        high_run_colonizations = high_sim_output[1,:]

        sample_outputs[var_changed] = [changed_low, changed_high, low_run_colonizations, high_run_colonizations, low_run_infections, high_run_infections]

    return sample_outputs        

def plot_sens_mag(sample_outputs, mode="mean", bar_labels=None):
    bar_outputs = {}
    for variable in sample_outputs.keys():
        changed_low, changed_high, low_run_colonizations, high_run_colonizations, low_run_infections, high_run_infections = sample_outputs[variable]
        infection_delta = np.abs(high_run_infections-low_run_infections)
        if mode == "mean":
            bar_outputs[variable] = np.mean(infection_delta)
        elif mode == "final":
            bar_outputs[variable] = infection_delta[-1]
        elif isinstance(mode, np.ndarray):
            bar_outputs[variable] = infection_delta*mode/np.sum(mode)

    if bar_labels is None:
        bar_labels = bar_outputs.keys()
    
    plt.bar(bar_labels, bar_outputs.values(), width=0.1)
    plt.xticks(rotation=45, ha="right")  # optional: improves readability
    plt.ylabel(f"Change in proportion {mode} infection proportion")
    plt.title("Sensitivity of model to parameter variation")
    plt.tight_layout()
    plt.show()

def sens_plotting(run_cols, run_infs):
    _, axs = plt.subplots(1,2)
    median_cols = np.median(run_cols, axis=0)
    median_infs = np.median(run_infs, axis=0)
    num_runs, num_years = run_cols.shape

    for i in range(0, num_runs):
        axs[0].plot(range(0,num_years),run_cols[i,:],color="r",alpha=0.2)
        axs[1].plot(range(0,num_years),run_infs[i,:],color="r",alpha=0.2)

    axs[0].plot(range(0,num_years),median_cols,color="black",marker="*")
    axs[0].set_title("ESBLE-E Colonization")
    axs[0].set_ylabel("Proportion of population")
    axs[0].set_xlabel("Year")

    axs[1].plot(range(0,num_years),median_infs,color="black",marker="*")
    axs[1].set_title("ESBLE-E Infections")
    axs[1].set_xlabel("Year")

    plt.show()

def plotting_fn(input_val=None, sub_folder=None, filename=None):
    if input_val is not None:
        x=input_val
    elif filename is not None:
        cwd=os.getcwd()
        save_loc = os.path.join(cwd, "focused_antibiotics", "output")
        if sub_folder is not None:
            save_loc = os.path.join(save_loc, sub_folder)
        save_loc = os.path.join(save_loc, f"{filename}.npy")
        x = np.load(save_loc)

    yearly_antibiotics = x[3:-1,:]
    _, axs = plt.subplots(1,2)
    
    axs[0].plot(range(0,yearly_antibiotics.shape[1]),x[0,:],label="Non-detectable", marker="o")
    axs[0].plot(range(0,yearly_antibiotics.shape[1]),x[1,:],label="Colonized", marker="x")
    #axs[0].plot(range(0,yearly_antibiotics.shape[1]),x[2,:],label="High colonization", marker="s")
    axs[0].set_title("ESBLE-E Colonization")
    axs[0].set_ylabel("Proportion of population")
    axs[0].set_xlabel("Year")
    axs[0].legend()

    axs[1].plot(range(0,yearly_antibiotics.shape[1]),x[-1,:],label="ESBLE-E infections", color="r", marker="*")
    axs[1].set_title("ESBL-E infections")
    axs[1].set_xlabel("Year")
    axs[1].set_ylabel("Proportion of population")
    plt.show()

def compare_two(x,y,scale_factor=1,
                col_labels=["Detectable carriage scenario 1", "Detectable carriage scenario 2"],
                inf_labels=["ESBLE-E infections 1", "ESBLE-E infections 2"]):
    yearly_antibiotics = x[3:-1,:]
    _, axs = plt.subplots(1,2)
    
    #axs[0].plot(range(0,yearly_antibiotics.shape[1]),scale_factor*x[0,:],label="Non-detectable 1", marker="o")
    axs[0].plot(range(0,yearly_antibiotics.shape[1]),scale_factor*x[1,:],label=col_labels[0], marker="x", color="r")
    #axs[0].plot(range(0,yearly_antibiotics.shape[1]),scale_factor*x[2,:],label="High colonization 1", marker="s")
    #axs[0].plot(range(0,yearly_antibiotics.shape[1]),scale_factor*y[0,:],label="Non-detectable 2", marker="o")
    axs[0].plot(range(0,yearly_antibiotics.shape[1]),scale_factor*y[1,:],label=col_labels[1], marker="*", color="black")
    #axs[0].plot(range(0,yearly_antibiotics.shape[1]),scale_factor*y[2,:],label="High colonization 2", marker="s")
    axs[0].set_title("ESBLE-E Colonization")
    axs[0].set_ylabel("Proportion of population")
    axs[0].set_xlabel("Year")
    axs[0].legend()
    axs[0].grid()

    axs[1].plot(range(0,yearly_antibiotics.shape[1]),scale_factor*x[-1,:],label=inf_labels[0], color="r", marker="x")
    axs[1].plot(range(0,yearly_antibiotics.shape[1]),scale_factor*y[-1,:],label=inf_labels[1], color="black", marker="*")
    axs[1].set_title("ESBL-E infections")
    axs[1].set_xlabel("Year")
    axs[1].set_ylabel("Proportion of population")
    axs[1].grid()
    axs[1].legend()
    plt.show()

def antibiotic_scenario(start_anti_fracs, num_years, mode="constant", dec_value=0.7, floor_frac=0):
    if mode == "zero_out":
        return np.zeros((num_years, len(start_anti_fracs)))
    if mode == "constant":
        return np.stack((start_anti_fracs,)*num_years)
    if mode == "linear":
        x = np.zeros((num_years, len(start_anti_fracs)))
        x[0,:] = start_anti_fracs
        for i in range(1, num_years):
            x[i,:] = np.maximum(x[i-1,:]-dec_value,floor_frac*start_anti_fracs)
        return x
    if mode == "exponential":
        x = np.zeros((num_years, len(start_anti_fracs)))
        x[0,:] = start_anti_fracs
        for i in range(1, num_years):
            x[i,:] = dec_value*x[i-1,:]
        return x
    else:
        raise ValueError("Invalid mode, scenario not implemented")

def infections(x, antibiotic_probs, risk_factors, infection_probs, col_to_inf_risk):
    if len(antibiotic_probs) == len(risk_factors) + 1:
        antibiotic_probs = antibiotic_probs[:-1]
    cum_anti_prob = 1-np.prod(1-np.array(antibiotic_probs)*np.array(risk_factors))
    mod_inf_probs = infection_probs*np.array([1,(1-cum_anti_prob)+col_to_inf_risk*cum_anti_prob])  # exposure to antibiotics doubles risk factor
    return np.dot(x, mod_inf_probs)

def run_simulation(pars, plot_results=True, save_results=False, sub_folder=None, filename=None, mode="constant", dec_value=0.7, floor_frac=0.0, print_mat=False, decay_travel=False):
    x0 = np.array([1-pars[-2],pars[-2]])
    if decay_travel:
        full_anti_list = deepcopy(pars[-3])
        full_anti_list.append(pars[8])
        start_anti_fracs = np.array(full_anti_list)
    else:
        start_anti_fracs = np.array(pars[-3])
    
    num_years = pars[-1]
    col_to_inf_risk = pars[0]
    #norm_col_prob = pars[1]
    risk_factors = pars[2]
    yearly_antibiotics = antibiotic_scenario(start_anti_fracs, num_years, mode=mode, dec_value=dec_value, floor_frac=floor_frac)
    x = np.zeros((1+len(x0)+len(start_anti_fracs),len(yearly_antibiotics)+1))
    infection_probs = np.array(pars[-4])
    x[:2,0] = x0
    x[2:-1,0] = start_anti_fracs
    x[-1,0] = infections(x0, start_anti_fracs, risk_factors, infection_probs, col_to_inf_risk)  #np.dot(x0, infection_probs)
    for i,antibiotic_probs in enumerate(yearly_antibiotics):
        t=i+1 # deal with the offset between python and counting years
        A_t = matrix_t(x[:,t-1], antibiotic_probs, pars[:-4], print_mat=print_mat)  # we leave out the infection probability, matrix builder doesn't need it
        x[:2,t] = np.matmul(A_t,x[:2,t-1])
        x[2:-1,t] = antibiotic_probs
        x[-1:,t] = infections(x[:2,t], antibiotic_probs, risk_factors, infection_probs, col_to_inf_risk)  #np.dot(x[:2,t], infection_probs) 

    if plot_results:
        plotting_fn(input_val=x)

    if save_results:
        cwd = os.getcwd()
        save_loc = os.path.join(cwd, "focused_antibiotics", "output")
        
        # useful functionality for sensitivity analysis
        if sub_folder is not None:
            save_loc = os.path.join(save_loc, sub_folder)
            if not os.path.exists(save_loc):
                os.mkdir(save_loc)
        
        if filename is None:
            datestring=str(dt.now())
            pieces = datestring.split(" ")
            subpieces = pieces[1].split(".")
            filename = "_".join(pieces[0].split("-"))+"_"+"_".join(subpieces[0].split(":"))+"_"+subpieces[1]
        
        save_loc = os.path.join(save_loc, filename)
        np.save(save_loc, x)
    
    return x, filename

def equilibrium_simulation(pars, plot_results=True, save_results=False, sub_folder=None, filename=None, mode="constant", dec_value=0.7, floor_frac=0.0, print_mat=False, decay_travel=False):
    x0 = np.array(pars[-2])
    start_anti_fracs = np.array(pars[-3])
    num_years = pars[-1]
    col_to_inf_risk = pars[0]
    #norm_col_prob = pars[1]
    risk_factors = pars[2]
    yearly_antibiotics = antibiotic_scenario(start_anti_fracs, num_years, mode=mode, dec_value=dec_value, floor_frac=floor_frac)
    x = np.zeros((1+len(x0)+len(start_anti_fracs),len(yearly_antibiotics)+1))
    infection_probs = np.array(pars[-4])
    x[:2,0] = x0
    x[2:-1,0] = start_anti_fracs
    x[-1,0] = infections(x0, start_anti_fracs, risk_factors, infection_probs, col_to_inf_risk)  #np.dot(x0, infection_probs)
    for i,antibiotic_probs in enumerate(yearly_antibiotics):
        t=i+1 # deal with the offset between python and counting years
        # A_t = matrix_t(x[:,t-1], antibiotic_probs, pars[:-4], print_mat=print_mat)  # we leave out the infection probability, matrix builder doesn't need it
        # x[:2,t] = np.matmul(A_t,x[:2,t-1])
        calc_eq = par_equilibrium(x[:2,t-1], antibiotic_probs, pars[:-4])
        x[:2,t] = np.array([calc_eq[0], 1-calc_eq[0]])
        x[2:-1,t] = antibiotic_probs
        x[-1:,t] = infections(x[:2,t], antibiotic_probs, risk_factors, infection_probs, col_to_inf_risk)  #np.dot(x[:2,t], infection_probs) 

    if plot_results:
        plotting_fn(input_val=x)

    if save_results:
        cwd = os.getcwd()
        save_loc = os.path.join(cwd, "focused_antibiotics", "output")
        
        # useful functionality for sensitivity analysis
        if sub_folder is not None:
            save_loc = os.path.join(save_loc, sub_folder)
            if not os.path.exists(save_loc):
                os.mkdir(save_loc)
        
        if filename is None:
            datestring=str(dt.now())
            pieces = datestring.split(" ")
            subpieces = pieces[1].split(".")
            filename = "eq_run_"+"_".join(pieces[0].split("-"))+"_"+"_".join(subpieces[0].split(":"))+"_"+subpieces[1]
        
        save_loc = os.path.join(save_loc, filename)
        np.save(save_loc, x)
    
    return x, filename

# LLM-assisted function
def fit_vars_sensitivity(
    cfg,
    low_trans=0.0,
    high_trans=0.4,
    mode="linear",
    dec_value=0.01,
    floor_frac=0.2,
):
    pars = [cfg[x] for x in par_names]
    selected_non_detect = 1 - float(cfg["start_col_dist"])
    pairs = np.asarray(
        possible_parameters(
            selected_non_detect,
            np.array(cfg["start_anti_fracs"]),
            pars[:-4],
            np.linspace(low_trans, high_trans, num=1000),
        )
    )
    simulation_results = []

    for dem_prob, house_trans in pairs:
        sim_pars = list(pars)  # don't modify the original parameters
        sim_pars[3] = dem_prob
        sim_pars[5] = house_trans

        x, _ = run_simulation(
            sim_pars,
            plot_results=False,
            save_results=False,
            mode=mode,
            dec_value=dec_value,
            floor_frac=floor_frac,
            decay_travel=decay_travel,
        )

        simulation_results.append(
            {
                "dem_prob": dem_prob,
                "house_trans": house_trans,
                "x": x,
            }
        )

    # Shape = (number of simulations, rows, years)
    all_x = np.stack([result["x"] for result in simulation_results])

    years = np.arange(all_x.shape[2])

    # Extract trajectories across simulations
    colonized = all_x[:, 1, :]
    sim_infections = all_x[:, -1, :]

    # Arrange two plots on top and one centered below
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(2, 4)

    ax0 = fig.add_subplot(gs[0, 0:2])
    ax1 = fig.add_subplot(gs[0, 2:4])
    ax2 = fig.add_subplot(gs[1, 1:3])

    for trajectory in colonized:
        ax0.plot(years, trajectory, color="C1", alpha=0.05, linewidth=0.5)

    ax0.fill_between(
        years,
        colonized.min(axis=0),
        colonized.max(axis=0),
        color="C1",
        alpha=0.18,
        label="Colonized range",
        zorder=2,
    )

    ax0.plot(
        years,
        np.median(colonized, axis=0),
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="Colonized median",
        zorder=5,
    )

    ax0.set_title("ESBLE-E Colonization")
    ax0.set_xlabel("Year")
    ax0.set_ylabel("Proportion of population")
    ax0.legend()
    ax0.grid(True)

    # Second graph: infections
    for trajectory in sim_infections:
        ax1.plot(years, trajectory, color="red", alpha=0.05, linewidth=0.5)

    ax1.fill_between(
        years,
        sim_infections.min(axis=0),
        sim_infections.max(axis=0),
        color="red",
        alpha=0.18,
        label="Infection range",
        zorder=2,
    )

    ax1.plot(
        years,
        np.median(sim_infections, axis=0),
        color="darkred",
        linestyle="--",
        linewidth=1.5,
        label="Infection median",
        zorder=5,
    )

    ax1.set_title("ESBL-E infections")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Proportion of population")
    ax1.grid(True)
    ax1.legend()

    # Third graph: parameter pairs
    house_trans_values = np.array(
        [result["house_trans"] for result in simulation_results]
    )
    dem_probs = np.array(
        [result["dem_prob"] for result in simulation_results]
    )

    ax2.plot(100 * house_trans_values, 100 * dem_probs)
    ax2.set_xlabel("Household transmissibility (%)")
    ax2.set_ylabel("Annual clearance probability (%)")
    ax2.set_title("Parameter pairs producing initial detectable carriage")
    ax2.grid(True)

    plt.tight_layout()
    plt.show()

def compare_pathways(country_names):
    model_probs = []
    for country in country_names:
        par_file = os.path.join(os.getcwd(),"focused_antibiotics","parameters",f"{country}_pars.yaml")
        with open(par_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        
        pars = [cfg[x] for x in par_names]
        _, norm_col_prob, risk_factors, _, house_lmbda, house_trans, food_acq, animal_acq, antibiotics_during_trip, travel_antibiotic_odds, per_travel, trips_lmbda, per_hosp, hosp_lmbda, pr_pu_prob, _, pr_pu_risk, = pars[:-4]
        start_col_frac = cfg["start_col_dist"]
        antibiotic_probs = cfg["start_anti_fracs"]

        # calculated values to be used in the transition matrix
        inverse_proton_pump_factor = (1-pr_pu_prob) + pr_pu_prob/pr_pu_risk  # for interaction between PPIs and antibiotics, expected value of 1/risk factor
        cum_anti_prob = 1-np.prod(1-norm_col_prob*np.array(antibiotic_probs)*np.array(risk_factors))*inverse_proton_pump_factor
        travel_anti_or = (1-antibiotics_during_trip) + antibiotics_during_trip*travel_antibiotic_odds
        mod_per_travel = np.array([travel_anti_or*p/((1-p)+travel_anti_or*p) for p in per_travel])
        travel_prob = 1-np.prod(np.array([poiss_mgf(np.log(1-mod_per_travel[i]), trips_lmbda[i]) for i in range(0, len(mod_per_travel))]))
        house_acq = house_trans*(1-poiss_mgf(np.log(start_col_frac), house_lmbda))
        proton_pump = norm_col_prob*min(risk_factors)*pr_pu_prob
        hospital = 1-poiss_mgf(np.log((1-per_hosp)),hosp_lmbda)
        model_probs.append([cum_anti_prob, travel_prob, proton_pump, hospital, food_acq, animal_acq])

    values = np.array(model_probs)
    n_series, n_groups = values.shape
    x = np.arange(n_groups)
    width = 0.8 / n_series

    for i, series in enumerate(values):
        plt.bar(x + (i - (n_series - 1) / 2) * width, series, width, label=country_names[i])

    plt.xticks(x, ["Antibiotics", "Travel", "PPI", "Hospital", "Food", "Animal"])
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # unpack the values in the configuration file
    country = "us"
    par_file = os.path.join(os.getcwd(),"focused_antibiotics","parameters",f"{country}_pars.yaml")
    with open(par_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    pars = [cfg[x] for x in par_names]
    prop_y0 = cfg["start_col_dist"]
    prop_eq = par_equilibrium(prop_y0, np.array(pars[-3]), pars[:-4])
    
    selected_non_detect = 1-float(cfg["start_col_dist"])
    pairs = np.asarray(possible_parameters(selected_non_detect, np.array(cfg["start_anti_fracs"]), pars[:-4], np.linspace(0.0, 0.4, num=1000)))
    dem_probs = pairs[:, 0]
    house_trans_values = pairs[:, 1]

    #fit_vars_sensitivity(cfg)
    #compare_pathways(["us", "france"])

    # x,_ = run_simulation(pars,sub_folder="default", save_results=False, plot_results=False, mode="linear", dec_value=0.01, floor_frac=0.2)
    # y,_ = equilibrium_simulation(pars,sub_folder="default", save_results=False, plot_results=False, mode="linear", dec_value=0.01, floor_frac=0.2)
    
    # x,_ = run_simulation(pars,sub_folder="default", save_results=False, plot_results=False, mode="constant")
    x,_ = run_simulation(pars,sub_folder="default", save_results=False, plot_results=False, mode="linear", dec_value=0.01, floor_frac=0.2)
    y,_ = run_simulation(pars,sub_folder="default", save_results=False, plot_results=False, mode="linear", dec_value=0.01, floor_frac=0.2, decay_travel=True)
    compare_two(x,y, col_labels=["Systemic abx use", "Focused abx use"], inf_labels=["Systemic abx use", "Focused abx use"])

    # sens_par_file = os.path.join(os.getcwd(),"focused_antibiotics","parameters","2_state_sensitivity.yaml")
    # with open(sens_par_file, "r", encoding="utf-8") as f:
    #     cfg = yaml.safe_load(f)
    
    # immutable_pars = [cfg[x] for x in par_names]
    # run_sens_test(immutable_pars, num_samples=1000, mode="linear", dec_value=0.005, floor_frac=0.5, show_col=True)
    # sample_outs = sens_mag_test(cfg, mode="linear", dec_value=0.01, floor_frac=0.2)
    # plot_sens_mag(sample_outs, mode="final")
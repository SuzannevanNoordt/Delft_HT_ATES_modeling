# %% [markdown]
# # Header: Testing fine grids and coarse grids for survey 1
# 
# Goals:
# - test computation time of the fine and coarse grids for survey 1
# 
# v5: attempting to parallelize over sources in different locations (not expecting much effect compared to frequency)

# %% [markdown]
# # Code

# %%
import emg3d
import empymod
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from Emg3d_extra_grid_functions_v26 import *

plt.style.use('bmh')

# Comment this out on Google Colab
#%matplotlib widget

# %% [markdown]
# ## Functions

# %% [markdown]
# ### Load empymod values to grid
# 
# Usually we use plot_slice to plot values, but this interpolates the output to cell centers (Ez values live on the edges).
# To compare emg3d results with empymod I write a function that directly plots the results using matplotlib without interpolation.
# 
# Note: we can only use the inner domain where no cell stretching is taking place: y = [-300, 300], z = [-250, -5] & cell width is constant

# %%
def higher_or_lower(value1, value2):
    return (value2-value1)/np.abs(value1-value2)

# %%
def find_distance_1d(value1, coord_list):
    distances = []
    for value2 in coord_list:
        distances.append(np.abs(value1-value2))
    return np.argmin(distances)

# %% [markdown]
# To insert the empymod values into the grid we need to put the values in the right location.
# Ez field values are saved on the vertical edges of the grid cells, calculated at the center of the cell
# Therefore we need to calculate empymod results on the vertical edges of grid cells as well
# So for each receiver the x,y coordinates are given by cell centers
# And the z-coordinate is given by the cell edges
# 
# We replace values in a dummy grid in the locations inside the domain.
# We make sure the values correspond to the correct cell, and then can fix domain issues later

# %%
normal_dict = {'X': [0, 1, 2], 'Y': [1, 0, 2], 'Z' : [1, 2, 0]}

def find_Ez_slice_corners(grid, normal = 'X', slice_loc = 0, range_x=[-300, 300], range_y=[-300, 25]):

    # We need to understand where to take the slice in x,y,z coordinates
    arg_locs = [[slice_loc, slice_loc], range_x, range_y]
    arg_to_xyz = normal_dict[normal]
    x_min, y_min, z_min = arg_locs[arg_to_xyz[0]][0], arg_locs[arg_to_xyz[1]][0], arg_locs[arg_to_xyz[2]][0]
    x_max, y_max, z_max = arg_locs[arg_to_xyz[0]][1], arg_locs[arg_to_xyz[1]][1], arg_locs[arg_to_xyz[2]][1]

    # Now we locate the indeces of the required cells in the grid, noting that we acquire the Ez field values on the vertical edges
    ix_min = find_distance_1d(x_min, grid.nodes_x)
    ix_max = find_distance_1d(x_max, grid.nodes_x)
    iy_min = find_distance_1d(y_min, grid.nodes_y)
    iy_max = find_distance_1d(y_max, grid.nodes_y)
    iz_min = find_distance_1d(z_min, grid.cell_centers_z)
    iz_max = find_distance_1d(z_max, grid.cell_centers_z)

    return [ix_min, ix_max, iy_min, iy_max, iz_min, iz_max]

# %%
def find_Ez_slice_locs(grid, i_corners):
    
    x_locs = []
    y_locs = []
    z_locs = []
    for ix in np.arange(i_corners[0], i_corners[1]+1):
        x_locs.append(grid.nodes_x[ix])
    for iy in np.arange(i_corners[2], i_corners[3]+1):
        y_locs.append(grid.nodes_y[iy])
    for iz in np.arange(i_corners[4], i_corners[5]+1):
        z_locs.append(grid.cell_centers_z[iz])

    return [x_locs, y_locs, z_locs]

# %%
normal_dict2 = {'X' : [0, 1, 2], 'Y' : [1, 0, 2], 'Z' : [2, 0, 1]}

def empymod_domain(xyz_locs, inp, normal = 'X'):
        #when normal is 'X' I want to use all the y-coordinates at once

        responses = np.zeros((len(xyz_locs[0]), len(xyz_locs[1]), len(xyz_locs[2])), dtype=complex)
        len_range_y = len(xyz_locs[normal_dict2[str(normal)][2]])

        #Two of these should use only the first index, the normal and one other
        for i in np.arange(len_range_y):
            if normal == 'X':
                receivers = [xyz_locs[0][0], xyz_locs[1], xyz_locs[2][i], 0, 90]
                responses[0,:,i] = empymod.bipole(rec = receivers, **inp)
            elif normal == 'Y':
                receivers = [xyz_locs[0], xyz_locs[1][0], xyz_locs[2][i], 0, 90]
                responses[:,0,i] = empymod.bipole(rec = receivers, **inp)
            elif normal == 'Y':
                receivers = [xyz_locs[0], xyz_locs[1][i], xyz_locs[2][0], 0, 90]
                responses[:,i,0] = empymod.bipole(rec = receivers, **inp)

        return responses

# %%
def empymod_to_grid(grid, inp, normal = 'X', slice_loc = 0, range_x=[-300, 300], range_y=[-300, 25]):

    #Insert 0 values into grid, we assume we are computing Ez values
    grid_values = np.zeros((grid.shape_nodes[0], grid.shape_nodes[1], grid.shape_cells[2]), dtype=complex)

    #Find corner indeces
    i_corners = find_Ez_slice_corners(grid, normal, slice_loc, range_x, range_y)
    print(i_corners)

    # Find receiver locations to compute
    xyz_locs = find_Ez_slice_locs(grid, i_corners)

    #Compute responses for the receiver locations
    responses = empymod_domain(xyz_locs, inp, normal)

    #Insert into grid
    grid_values[i_corners[0]:i_corners[1]+1, i_corners[2]:i_corners[3]+1, i_corners[4]:i_corners[5]+1] = responses

    return grid_values, i_corners, xyz_locs

# %% [markdown]
# ## Construct survey

# %%
# Source
src_coords = [(0, -120, 0, 90.0, 0.0),
              (0, -30, 0, 90.0, 0.0),
              (0, 30, 0, 90.0, 0.0),
              (0, 105, 0, 90.0, 0.0),
              (-75, -45, 0, 0.0, 0.0),
              (-75, 45, 0, 0.0, 0.0),
              (-30, 45, 0, 0.0, 0.0),
              (30, 45, 0, 0.0, 0.0),
              (75, -45, 0, 0.0, 0.0),
              (75, 45, 0, 0.0, 0.0)]
src = []
for src_coord in src_coords:
    src.append(emg3d.surveys.txrx_coordinates_to_dict(emg3d.TxElectricDipole, src_coord, length=30))

# Source frequency
frequency = 1

# Receiver offsets
offsets = np.arange(0, 300, 7.5)  # 300 m long receiver line

# receiver-array: x, y, z, azimuth, dip
rec_x = offsets*0
rec_y = [75]*len(offsets)
rec_z = -offsets  # z-directed, Ez response
rec = emg3d.surveys.txrx_coordinates_to_dict(
        emg3d.RxElectricPoint,
        (rec_x, rec_y, rec_z, 0.0, 90.0)
)

# Layer boundaries
# We idealize the depth model here a bit, to have cells of 10m in depth
depth = [0, -50, -80, -120, -190]

# Layer resistivities in Ohm.m for the baseline
resistivities_base = np.array([1e8, 52.0, 38.0, 26.0, 29.5, 17.5]) # base incl. air (lower res, because of 3D modelling)


# %%
f_survey = emg3d.surveys.Survey(
    name='Fine survey',  # Name of the survey
    sources=src,               # Source coordinates
    receivers=rec,             # Receiver coordinates
    frequencies=frequency,   # One frequency
)

c_survey = emg3d.surveys.Survey(
    name='Coarse survey',  # Name of the survey
    sources=src,               # Source coordinates
    receivers=rec,             # Receiver coordinates
    frequencies=frequency,   # One frequency
)

# Let's have a look at the survey:
f_survey

# %% [markdown]
# ## Create grids & models

# %%
# Create fine grids and models per source
f_grid = emg3d.construct_mesh(
    center=(0,0,0),                                 # Center of wanted grid
    frequency=frequency,                            # Frequency we will use the grid for
    properties=[25, 1e8],                           # Reference resistivity
    domain=([-100, 100], [-170, 150], [-300, 25]),   # Domain in which we want precise results
    center_on_edge=True,
    min_width_limits = [5, 5, 2.5],
)

# Pre-allocate an array with number of cells corresponding to our grid
res_base = np.ones(f_grid.shape_cells)

# Layered base model: Fill in layered resistivities into our grid and create model
dd = np.r_[np.inf, depth, -np.inf]
for j in range(len(resistivities_base)):
    res_base[:, :, (f_grid.cell_centers_z > dd[j+1]) & (f_grid.cell_centers_z <= dd[j])] = resistivities_base[j]

f_model_base = emg3d.Model(f_grid, property_x=res_base, mapping='Resistivity')

# %%
f_grid  # mesh info
#grid.plot_grid() # plotting the grid

# %%

c_grid = emg3d.construct_mesh(
    center=(0,0,0),                                 # Center of wanted grid
    frequency=frequency,                            # Frequency we will use the grid for
    properties=[25, 1e8],                           # Reference resistivity
    domain=([-105, 105], [-150, 135], [-250, 5]),   # Domain in which we want precise results
    center_on_edge=True,
    min_width_limits = [15, 15, 5],
)

# Pre-allocate an array with number of cells corresponding to our grid
res_base = np.ones(c_grid.shape_cells)

# Layered base model: Fill in layered resistivities into our grid and create model
dd = np.r_[np.inf, depth, -np.inf]
for j in range(len(resistivities_base)):
    res_base[:, :, (c_grid.cell_centers_z > dd[j+1]) & (c_grid.cell_centers_z <= dd[j])] = resistivities_base[j]

c_model_base = emg3d.Model(c_grid, property_x=res_base, mapping='Resistivity')

# %%
c_grid  # mesh info
#grid.plot_grid() # plotting the grid

# %%
f_simulation = emg3d.simulations.Simulation(
        name='Fine simulation',    # A name for this simulation
        survey=f_survey,        # Our survey instance
        model=f_model_base,          # The model
        gridding='both',      # Frequency- and source-dependent meshes
        max_workers=4,        # How many parallel jobs
        # solver_opts,        # Any parameter to pass to emg3d.solve
        #gridding_opts=gopts,  # Gridding options
        receiver_interpolation = "linear" #Needed for correct computation of the gradient
    )

# %%
c_simulation = emg3d.simulations.Simulation(
        name='Coarse simulation',    # A name for this simulation
        survey=c_survey,        # Our survey instance
        model=c_model_base,          # The model
        gridding='both',      # Frequency- and source-dependent meshes
        max_workers=4,        # How many parallel jobs
        # solver_opts,        # Any parameter to pass to emg3d.solve
        #gridding_opts=gopts,  # Gridding options
        receiver_interpolation = "linear" #Needed for correct computation of the gradient
    )

# %% [markdown]
# ## Simulation of baseline model

# %% [markdown]
# ### Emg3d simulation
# 
# Takes +/- 17 minutes per source

# %%
# Compute results for the fine grid and store in lists

f_simulation.compute(observed=True)
f_emg3d_rec_lines = f_simulation.survey.data.observed

# %%
# Compute results for the coarse grid

c_simulation.compute(observed=True)
c_emg3d_rec_lines = f_simulation.survey.data.observed

# %% [markdown]
# ### Empymod simulation

# %%
# define the input that stays the same for all models
inp2 = {
    'depth': depth,
    'freqtime': frequency,
    'srcpts': 5,  # Models the finite-length source as 5 point sources with Gaussian Quadrature
    'htarg': {'pts_per_dec': -1},  # Faster computation
    'verb': 1,
    'strength': 1,
    'res':resistivities_base
}

# %%
#For the fine grid

f_empy_rec_lines = []
f_empy_fields = []
f_i_corners = []
f_xyz_locs_list = []

for i in np.arange(len(src_coords)):
    inp2['src'] = src_coords[i]

    # Compute field
    f_empy_field, i_corners, f_xyz_locs = empymod_to_grid(f_grid, inp2, normal = 'X', slice_loc = 0, range_x=[-750, 750], range_y=[-1000, 1000])
    f_empy_fields.append(f_empy_field)
    f_i_corners.append(i_corners)
    f_xyz_locs_list.append(f_xyz_locs)

    # Get receiver line response
    f_empy_rec_lines.append(empymod.bipole(**inp2, rec = rec))

# %%
#For the coarse grid

c_empy_rec_lines = []
c_empy_fields = []
c_i_corners = []
c_xyz_locs_list = []

for i in np.arange(len(src_coords)):
    inp2['src'] = src_coords[i]

    # Compute field
    c_empy_field, i_corners, c_xyz_locs = empymod_to_grid(c_grid, inp2, normal = 'X', slice_loc = 0, range_x=[-750, 750], range_y=[-1000, 1000])
    c_empy_fields.append(c_empy_field)
    c_i_corners.append(i_corners)
    c_xyz_locs_list.append(c_xyz_locs)

    # Get receiver line response
    c_empy_rec_lines.append(empymod.bipole(**inp2, rec = rec))

# %% [markdown]
# ### Plots

# %%
# Plot differences only

src_nrs = np.arange(len(src_coords))

fig3, (ax31, ax32, ax33) = plt.subplots(1, 3, figsize=(11, 6), constrained_layout=True)

fig3.suptitle("Fine grid: difference with empymod")
plt.rcParams["font.size"] = 12

ax31.set_title('$|Ez|$ (V/m)')
ax32.set_title('$\\Delta |Ez|$ (V/m)')
ax33.set_title('%$\\Delta |Ez|$ (V/m)')

for src_nr in src_nrs:
    
    g_base = f_emg3d_rec_lines[src_nr] #emg3d
    e_base = f_empy_rec_lines[src_nr] #empymod

    ax31.plot(g_base.amp(), -offsets, 'C'+str(src_nr), marker='o', fillstyle= 'none', label = str(src_coords[src_nr]), linewidth=2)
    ax31.plot(e_base.amp(), -offsets, 'C'+str(src_nr), '--', linewidth=2) # scale your emg3d amplitues by the source length
        
    ax32.plot(np.abs(g_base.amp()-e_base.amp()), -offsets, 'C'+str(src_nr), marker='o', fillstyle='none', linewidth=2)
    ax32.set_xlim([0, 1e-7])

    ax33.plot(100*np.abs((g_base.amp()-e_base.amp())/e_base.amp()), -offsets, 'C'+str(src_nr), marker='o', fillstyle='none', linewidth=2)
    ax33.set_xlim([0, 1])

ax31.set_xscale('log')
#ax31.set_xlim([1e-7, 1e-6])
ax31.legend(bbox_to_anchor=(0,1), fontsize=9)
ax31.grid(visible=True, which='both')

ax34 = ax31.twiny()
ax34.hlines(depth, 0, 1, color='gray', ls=':', zorder=-1)
for i in np.arange(1,len(depth)):
    ax34.text(0, depth[i]+3, str(resistivities_base[i])+' $\\Omega$m', color='gray', fontsize=15)
ax34.set_axis_off()

# %%
# Plot differences only

src_nrs = np.arange(len(src_coords))

fig3, (ax31, ax32, ax33) = plt.subplots(1, 3, figsize=(11, 6), constrained_layout=True)

fig3.suptitle("Fine grid: difference with empymod")
plt.rcParams["font.size"] = 12

ax31.set_title('$Re(Ez)$ (V/m)')
ax32.set_title('$\\Delta Re(Ez)$ (V/m)')
ax33.set_title('%$\\Delta Re(Ez)$')

for src_nr in src_nrs:
    
    g_base = f_emg3d_rec_lines[src_nr] #emg3d
    e_base = f_empy_rec_lines[src_nr] #empymod

    ax31.plot(np.real(g_base), -offsets, 'C'+str(src_nr), marker='o', fillstyle= 'none', label = str(src_coords[src_nr]), linewidth=2)
    ax31.plot(np.real(e_base), -offsets, 'C'+str(src_nr), '--', linewidth=2) # scale your emg3d amplitues by the source length
        
    ax32.plot(np.abs(np.real(g_base)-np.real(e_base)), -offsets, 'C'+str(src_nr), marker='o', fillstyle='none', linewidth=2)
    ax32.set_xlim([0, 1e-7])

    ax33.plot(100*np.abs((np.real(g_base)-np.real(e_base))/np.real(e_base)), -offsets, 'C'+str(src_nr), marker='o', fillstyle='none', linewidth=2)
    ax33.set_xlim([0, 1])

ax31.set_xscale('log')
#ax31.set_xlim([1e-7, 1e-6])
ax31.legend(bbox_to_anchor=(0,1), fontsize=9)
ax31.grid(visible=True, which='both')

ax34 = ax31.twiny()
ax34.hlines(depth, 0, 1, color='gray', ls=':', zorder=-1)
for i in np.arange(1,len(depth)):
    ax34.text(0, depth[i]+3, str(resistivities_base[i])+' $\\Omega$m', color='gray', fontsize=15)
ax34.set_axis_off()

# %%
# Plot differences only

src_nrs = np.arange(len(src_coords))

fig3, (ax31, ax32, ax33) = plt.subplots(1, 3, figsize=(11, 6), constrained_layout=True)

fig3.suptitle("Fine grid: difference with empymod")
plt.rcParams["font.size"] = 12

ax31.set_title('$Im(Ez)$ (V/m)')
ax32.set_title('$\\Delta Im(Ez)$ (V/m)')
ax33.set_title('%$\\Delta Im(Ez)$')

for src_nr in src_nrs:
    
    g_base = f_emg3d_rec_lines[src_nr] #emg3d
    e_base = f_empy_rec_lines[src_nr] #empymod

    ax31.plot(np.imag(g_base), -offsets, 'C'+str(src_nr), marker='o', fillstyle= 'none', label = str(src_coords[src_nr]), linewidth=2)
    ax31.plot(np.imag(e_base), -offsets, 'C'+str(src_nr), '--', linewidth=2) # scale your emg3d amplitues by the source length
        
    ax32.plot(np.abs(np.imag(g_base)-np.imag(e_base)), -offsets, 'C'+str(src_nr), marker='o', fillstyle='none', linewidth=2)
    ax32.set_xlim([0, 1e-11])

    ax33.plot(100*np.abs((np.imag(g_base)-np.imag(e_base))/np.imag(e_base)), -offsets, 'C'+str(src_nr), marker='o', fillstyle='none', linewidth=2)
    ax33.set_xlim([0, 1])

ax31.set_xscale('log')
#ax31.set_xlim([1e-7, 1e-6])
ax31.legend(bbox_to_anchor=(0,0.9), fontsize=9)
ax31.grid(visible=True, which='both')

ax34 = ax31.twiny()
ax34.hlines(depth, 0, 1, color='gray', ls=':', zorder=-1)
for i in np.arange(1,len(depth)):
    ax34.text(0, depth[i]+3, str(resistivities_base[i])+' $\\Omega$m', color='gray', fontsize=15)
ax34.set_axis_off()

# %%




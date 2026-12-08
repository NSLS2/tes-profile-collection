print(f"Loading {__file__!r} ...")

import os
import pandas as pd
import numpy as np


def Batch_E_fly(index=None):
    _linear_stage_plan_removed("Batch_E_fly")

    # root = "/home/xf08bm/Desktop/Users/"
    # root.withdraw()

    # file_path = filedialog.askopenfilename()
    file_path = os.path.join(get_ipython().profile_dir.location, 'config/BatchScan_Para.xls')
    data = np.array(pd.read_excel(file_path, sheet_name="E_fly", index_col=0))
    xy_fly_stage = xy_stage
    yield from bps.mv(mono.linear.velocity, 0.3)

    if index is None:
        index = range(data.shape[0])
    for ii in index:
        x = data[ii, 0]
        y = data[ii, 1]
        z = data[ii, 2]
        scan_title = data[ii, 3]
        operator = data[ii, 4]
        element = data[ii, 5]
        start = data[ii, 6]
        stop = data[ii, 7]
        step_size = data[ii, 8]
        num_scans = data[ii, 9]
        flyspeed = data[ii, 11]
        detector = data[ii, 10]
        if detector != "xs":
            raise ValueError("Only detector xs is supported")
        else:
            detector = xs

        yield from bps.mv(xy_fly_stage.x, x, xy_fly_stage.y, y, xy_fly_stage.z, z)
        yield from bps.mv(mono.linear.velocity, 0.1)
        yield from E_fly(
            scan_title,
            operator=operator,
            element=element,
            start=start,
            stop=stop,
            step_size=step_size,
            num_scans=num_scans,
            flyspeed=flyspeed,
            xspress3=detector,
        )


def Batch_xy_fly(index=None):
    # root = "/home/xf08bm/Desktop/Users/"
    # root.withdraw()

    # file_path = filedialog.askopenfilename()
    file_path = os.path.join(get_ipython().profile_dir.location, 'config/BatchScan_Para.xls')
    data = np.array(pd.read_excel(file_path, sheet_name="xy_fly", index_col=0).dropna())
    xy_fly_stage = xy_stage
    if index is None:
        index = range(data.shape[0])
    for ii in index:
        x = data[ii, 0]
        y = data[ii, 1]
        z = data[ii, 2]
        scan_title = data[ii, 9]
        operator = data[ii, 10]
        xstart = data[ii, 3]
        xstop = data[ii, 4]
        xstep_size = data[ii, 5]
        ystart = data[ii, 6]
        ystop = data[ii, 7]
        ystep_size = data[ii, 8]
        dwell_time = data[ii, 11]
        E_e = data[ii, 12]
        detector = data[ii, 13]
        if detector != "xs":
            detector = None

        yield from bps.mv(xy_fly_stage.x, x, xy_fly_stage.y, y, xy_fly_stage.z, z)
        yield from bps.sleep(2)
        yield from bps.mv(mono.bragg_energy, E_e)
        yield from xy_fly(
            scan_title=scan_title,
            beamline_operator=operator,
            dwell_time=dwell_time,
            xstart=xstart,
            xstop=xstop,
            xstep_size=xstep_size,
            ystart=ystart,
            ystop=ystop,
            ystep_size=ystep_size,
            xspress3=detector,
        )

def Batch_E_step(index=None, xspress3=None):
    # root = "/home/xf08bm/Desktop/Users/"
    # root.withdraw()

    # file_path = filedialog.askopenfilename()
    file_path = os.path.join(get_ipython().profile_dir.location, 'config/BatchScan_Para.xls')
    data = np.array(pd.read_excel(file_path, sheet_name="E_step", index_col=0).dropna())
    xy_fly_stage = xy_stage

    if index is None:
        index = range(data.shape[0])
    for ii in index:
        x = data[ii, 0]
        y = data[ii, 1]
        z = data[ii, 2]
        scan_title = data[ii, 3]
        operator = data[ii, 4]
        element = data[ii, 5]
        dwell_time = data[ii, 10]
        E_sections = list(map(float,data[ii, 8].strip('][').split(',')))
        detector = data[ii, 7]

        if type(data[ii, 9]) == int or type(data[ii, 9]) == float:
            Step_size = [data[ii, 9]]
        else:
            Step_size = list(map(float, data[ii, 9].strip('][').split(',')))
        num_scans = data[ii, 6]
        yield from bps.mv(xy_fly_stage.x, x, xy_fly_stage.y, y, xy_fly_stage.z, z)
        yield from E_Step_Scan(scan_title=scan_title,
                               operator=operator,
                               element=element,
                               dwell_time=dwell_time,
                               E_sections=E_sections,
                               step_size=Step_size,
                               num_scans=num_scans,
                               detector = detector,
                               edge="k",)

def Batch_XANES_mapping(index=None):

    file_path = os.path.join(get_ipython().profile_dir.location, 'config/BatchScan_Para.xls')
    data = np.array(pd.read_excel(file_path, sheet_name="XANES_mapping", index_col=0))
    xy_fly_stage = xy_stage
    if index is None:
        index = range(data.shape[0])
    for ii in index:
        x = data[ii, 0]
        y = data[ii, 1]
        z = data[ii, 2]
        scan_title = data[ii, 3]
        operator = data[ii, 4]
        element = data[ii, 5]
        E_sections = list(map(float,data[ii, 6].strip('][').split(',')))
        if type(data[ii, 7]) == int or type(data[ii, 7]) == float:
            Step_size = [data[ii, 7]]
        else:
            Step_size = list(map(float,data[ii, 7].strip('][').split(',')))
        xstart =  data[ii, 8]
        xstop =  data[ii, 9]
        x_stepsize =  data[ii, 10]
        ystart = data[ii, 11]
        ystop = data[ii, 12]
        y_stepsize = data[ii, 13]
        dwell_time = data[ii, 14]

        yield from bps.mv(xy_fly_stage.x, x, xy_fly_stage.y, y, xy_fly_stage.z, z)

        yield from XANES_mapping(
                scan_title = scan_title,
                beamline_operator=operator,
                element=element,
                dwell_time=dwell_time,
                E_sections=E_sections,
                step_size=Step_size,
                xstart=xstart,
                xstop=xstop,
                x_stepsize=x_stepsize,
                ystrat=ystart,
                ystop=ystop,
                y_stepsize=y_stepsize,
                xspress3=xs,
        )

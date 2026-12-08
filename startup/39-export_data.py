print(f"Loading {__file__!r} ...")

import numpy as np
import pandas as pd
import datetime
import tifffile
import time


def rechunk_fluor(uid):
    """
    Improve the fluor chunk shapes.
    Running this will greatly improve the data loading time.
    """

    # Find the shape of the fluor data.
    run = tiled_reading_client[uid]
    fluor_shape = run["primary"]["data"]["fluor"].shape

    # Find which descriptors have the fluor key in them.
    descriptor_indexes = [
        index
        for index, descriptor in enumerate(run["primary"].descriptors)
        if "fluor" in descriptor["data_keys"]
    ]

    # Override the default chunking.
    for index in descriptor_indexes:
        tiled_writing_client[uid]["primary"].patch_metadata(
            [
                {
                    "op": "add",
                    "path": f"/descriptors/{index}/data_keys/fluor/chunks",
                    "value": [
                        [1] * fluor_shape[0],
                        [fluor_shape[1]],
                        [fluor_shape[2]],
                        [fluor_shape[3]],
                    ],
                }
            ]
        )


def export_xy_fly(scanID=-1):
    run = tiled_reading_client[scanID]
    start = run.start
    dt = datetime.datetime.fromtimestamp(start["time"])
    filepath = os.path.expanduser(
        f"~/Users/Data/{start['operator']}/{dt.date().isoformat()}/xy_fly/"
        f"{start['scan_title']}-{start['scan_id']}-{start['operator']}-{dt.time().isoformat()}.log"
    )
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wt") as output_file:
        output_file.write(pprint.pformat(start))
    # Save to Lustre
    filepath = os.path.expanduser(
        f"/nsls2/data/tes/legacy/usersdata/Data/{start['operator']}/{dt.date().isoformat()}/xy_fly/"
        f"{start['scan_title']}-{start['scan_id']}-{start['operator']}-{dt.time().isoformat()}.log"
    )
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wt") as output_file:
        output_file.write(pprint.pformat(start))


def export_E_fly(scanID=-1):
    run = tiled_reading_client[scanID]
    start = run.start
    element = start["user_input"]["element"]
    roi = rois(element)

    d = run["primary"]["data"]["fluor"].read()
    If = np.sum(d[:, :, :, roi[0] : roi[1]], axis=-1)

    primary_data = run["primary"]["data"]
    I_TEY = primary_data["It"].read()[0]
    E = run["energy_bins"]["data"]["E_centers"].read()[0]
    I0 = primary_data["I0"].read()[0]
    # I_sclr_S = primary_data['S']
    Dwell_time = primary_data["dwell_time"].read()[0]

    dt = datetime.datetime.fromtimestamp(start["time"])

    file_head = {
        "beamline_id": "TES/8-BM of NSLS-II",
        "operator": start["operator"],
        "plan_name": start["plan_name"],
        "scan_id": start["scan_id"],
        "scan_title": start["scan_title"],
        "time": f"{dt.date().isoformat()} {dt.time().isoformat()}",
        "uid": start["uid"],
        "user_input": start["user_input"],
        "derived_input": start["derived_input"],
    }

    for ii in range(If.shape[0]):
        if If.shape[2] == 1:
            df = pd.DataFrame(
                {
                    "#Energy": E,
                    "Dwell_time": Dwell_time[ii + 1],
                    "I0": I0[ii + 1],
                    "I_TEY": I_TEY[ii + 1],
                    "If_CH1": If[ii, :, 0],
                    #'I_sclr_S': I_sclr_S[ii + 1]
                }
            )
        else:
            df = pd.DataFrame(
                {
                    "#Energy": E,
                    "Dwell_time": Dwell_time[ii + 1],
                    "I0": I0[ii + 1],
                    "I_TEY": I_TEY[ii + 1],
                    "If_CH1": If[ii, :, 0],
                    "If_CH2": If[ii, :, 1],
                    #'I_sclr_S': I_sclr_S[ii + 1]
                }
            )

        filepath = os.path.expanduser(
            f"~/Users/Data/{start['operator']}/{dt.date().isoformat()}/E_fly/"
            f"{start['scan_title']}-{start['scan_id']}-{start['operator']}-{dt.time().strftime('%H-%M-%S')}-{ii}.dat"
        )
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wt") as output_file:
            output_file.write(pprint.pformat(file_head, width=100))
            output_file.write("\n")
            output_file.write("\n")
            output_file.write("\n")

        df.to_csv(filepath, header=True, index=False, mode="a")
        print(f"Data exported to {filepath}")

        filepath = os.path.expanduser(
            f"/nsls2/data/tes/legacy/usersdata/Data/{start['operator']}/{dt.date().isoformat()}/E_fly/"
            f"{start['scan_title']}-{start['scan_id']}-{start['operator']}-{dt.time().strftime('%H-%M-%S')}-{ii}.dat"
        )
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wt") as output_file:
            output_file.write(pprint.pformat(file_head, width=100))
            output_file.write("\n")
            output_file.write("\n")
            output_file.write("\n")

        df.to_csv(filepath, header=True, index=False, mode="a")
        print(f"Data exported to {filepath}")


def _step_scan_energy(run):
    """Energy of each point of an E_Step_Scan run.

    The DCM Bragg energy readback when it was recorded, otherwise the
    requested points from the start document.
    """
    data = run["primary"]["data"]
    if "mono_bragg_energy" in data:
        return data["mono_bragg_energy"].read()
    return np.asarray(run.start["user_input"]["E_points"])


def _dcm_offsets(run):
    """DCM Bragg and YGap offsets recorded with the run, if any."""
    try:
        dcm_config = run["primary"]["config"]["mono_bragg_energy"]
        return {
            "dcm_bragg_offset": float(dcm_config["mono_bragg_energy_bragg_offset"].read()[0]),
            "dcm_ygap_offset": float(dcm_config["mono_bragg_energy_ygap_offset"].read()[0]),
        }
    except KeyError:
        return {}  # older runs, before the DCM offsets were recorded


def export_E_step(scanID=-1, scan_iter=0):

    run = tiled_reading_client[scanID]  # read data from databroker

    E = _step_scan_energy(run)

    I0 = run["primary"]["data"]["I0"].read()
    I_TEY = run["primary"]["data"]["fbratio"].read()
    It = run["primary"]["data"]["It"].read()
    # If_1_roi1 = h.table()['xs_channel1_rois_roi01_value_sum']
    # If_1_roi2 = h.table()['xs_channel1_rois_roi02_value_sum']
    # If_1_roi3 = h.table()['xs_channel1_rois_roi03_value_sum']
    # If_1_roi4 = h.table()['xs_channel1_rois_roi04_value_sum']

    If_1_roi1 = run["primary"]["data"][xs.channel01.mcaroi01.total_rbv.name].read()
    If_1_roi2 = run["primary"]["data"][xs.channel01.mcaroi02.total_rbv.name].read()
    If_1_roi3 = run["primary"]["data"][xs.channel01.mcaroi03.total_rbv.name].read()
    If_1_roi4 = run["primary"]["data"][xs.channel01.mcaroi04.total_rbv.name].read()

    # If_2_roi1 = h.table()['xs_channel2_rois_roi01_value_sum']
    # If_2_roi2 = h.table()['xs_channel2_rois_roi02_value_sum']
    # If_2_roi3 = h.table()['xs_channel2_rois_roi03_value_sum']
    # If_2_roi4 = h.table()['xs_channel2_rois_roi04_value_sum']

    # df = pd.DataFrame({'#Energy': E, 'I0': I0, 'I_TEY':I_TEY,
    #                   'If_CH1_roi1': If_1_roi1, 'If_CH1_roi2': If_1_roi2, 'If_CH1_roi3':If_1_roi3, 'If_CH1_roi4': If_1_roi4,
    #                   'If_CH2_roi1': If_2_roi1, 'If_CH2_roi2': If_2_roi2, 'If_CH2_roi3':If_2_roi3, 'If_CH2_roi4': If_2_roi4})
    df = pd.DataFrame(
        {
            "#Energy": E,
            "I0": I0,
            "It": It,
            "I_TEY": I_TEY,
            "If_CH1_roi1": If_1_roi1,
            "If_CH1_roi2": If_1_roi2,
            "If_CH1_roi3": If_1_roi3,
            "If_CH1_roi4": If_1_roi4,
        }
    )
    # df['#Energy'] = df1['#Energy'].str.rjust(13, " ")

    start = run.start
    dt = datetime.datetime.fromtimestamp(start["time"])

    file_head = {
        "beamline_id": "TES/8-BM of NSLS-II",
        "operator": start["operator"],
        "plan_name": start["plan_name"],
        "scan_id": start["scan_id"],
        "scan_title": start["scan_title"],
        "time": f"{dt.date().isoformat()} {dt.time().isoformat()}",
        "uid": start["uid"],
        #"user_input": start["user_input"],
        "derived_input": start["derived_input"],
    }
    file_head.update(_dcm_offsets(run))

    filepath = os.path.expanduser(
        f"~/Users/Data/{start['operator']}/{dt.date().isoformat()}/E_step/"
        f"{start['scan_title']}-{start['scan_id']}-{start['operator']}-{dt.time().strftime('%H-%M-%S')}-{scan_iter}.cvs"
    )
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, "wt") as output_file:
        output_file.write(pprint.pformat(file_head, width=100))
        output_file.write("\n")
        output_file.write("\n")
        output_file.write("\n")

    df.to_csv(filepath, header=True, index=False, mode="a")
    print(f"Data exported to {filepath}")
    # Save to Lustre
    filepath = os.path.expanduser(
        f"/nsls2/data/tes/legacy/usersdata/Data/{start['operator']}/{dt.date().isoformat()}/E_step/"
        f"{start['scan_title']}-{start['scan_id']}-{start['operator']}-{dt.time().strftime('%H-%M-%S')}-{scan_iter}.cvs"
    )
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, "wt") as output_file:
        output_file.write(pprint.pformat(file_head, width=100))
        output_file.write("\n")
        output_file.write("\n")
        output_file.write("\n")

    df.to_csv(filepath, header=True, index=False, mode="a")
    print(f"Data exported to {filepath}")


def tes_data(scanID=-1, scan_iter=0):
    h = db[scanID]
    start = h.start
    if start["plan_name"] == "E_fly" or start["plan_name"] == "Batch_E_fly":
        export_E_fly(scanID)
    elif start["plan_name"] == "list_scan":
        export_E_step(scanID, scan_iter)
    else:
        print(f"Plan_name is {start['plan_name']}.")


def export_Esmart_step(scanID=-1, scan_iter=0):
    run = tiled_reading_client[scanID]  # read data from databroker

    E = _step_scan_energy(run)

    I0 = run["primary"]["data"]["I0"].read()
    I_TEY = run["primary"]["data"]["fbratio"].read()
    It = run["primary"]["data"]["It"].read()
    If_1_roi1 = run["primary"]["data"]["xssmart_channel01_mcaroi01_total_rbv"].read()
    If_2_roi1 = run["primary"]["data"]["xssmart_channel02_mcaroi01_total_rbv"].read()
    If_3_roi1 = run["primary"]["data"]["xssmart_channel03_mcaroi01_total_rbv"].read()
    If_4_roi1 = run["primary"]["data"]["xssmart_channel04_mcaroi01_total_rbv"].read()

    # If_2_roi1 = h.table()['xs_channel2_rois_roi01_value_sum']
    # If_2_roi2 = h.table()['xs_channel2_rois_roi02_value_sum']
    # If_2_roi3 = h.table()['xs_channel2_rois_roi03_value_sum']
    # If_2_roi4 = h.table()['xs_channel2_rois_roi04_value_sum']

    # df = pd.DataFrame({'#Energy': E, 'I0': I0, 'I_TEY':I_TEY,
    #                   'If_CH1_roi1': If_1_roi1, 'If_CH1_roi2': If_1_roi2, 'If_CH1_roi3':If_1_roi3, 'If_CH1_roi4': If_1_roi4,
    #                   'If_CH2_roi1': If_2_roi1, 'If_CH2_roi2': If_2_roi2, 'If_CH2_roi3':If_2_roi3, 'If_CH2_roi4': If_2_roi4})
    #   df = pd.DataFrame({'#Energy': E, 'I0': I0, 'I_TEY': I_TEY,
    #                     'If_CH1_roi1': If_1_roi1})
    df = pd.DataFrame(
        {
            "#Energy": E,
            "I0": I0,
            "It": It,
            "I_TEY": I_TEY,
            "If_CH1_roi1": If_1_roi1,
            "If_CH2_roi1": If_2_roi1,
            "If_CH3_roi1": If_3_roi1,
            "If_CH4_roi1": If_4_roi1,
        }
    )

    # df['#Energy'] = df1['#Energy'].str.rjust(13, " ")

    start = run.start
    dt = datetime.datetime.fromtimestamp(start["time"])

    file_head = {
        "beamline_id": "TES/8-BM of NSLS-II",
        "operator": start["operator"],
        "plan_name": start["plan_name"],
        "scan_id": start["scan_id"],
        "scan_title": start["scan_title"],
        "time": f"{dt.date().isoformat()} {dt.time().isoformat()}",
        "uid": start["uid"],
        #"user_input": start["user_input"],
        "derived_input": start["derived_input"],
    }
    file_head.update(_dcm_offsets(run))

    filepath = os.path.expanduser(
        f"~/Users/Data/{start['operator']}/{dt.date().isoformat()}/E_step/"
        f"{start['scan_title']}-{start['scan_id']}-{start['operator']}-{dt.time().strftime('%H-%M-%S')}-{scan_iter}.cvs"
    )
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, "wt") as output_file:
        output_file.write(pprint.pformat(file_head, width=100))
        output_file.write("\n")
        output_file.write("\n")
        output_file.write("\n")

    df.to_csv(filepath, header=True, index=False, mode="a")
    print(f"Data exported to {filepath}")
    # Save to Lustre
    filepath = os.path.expanduser(
        f"/nsls2/data/tes/legacy/usersdata/Data/{start['operator']}/{dt.date().isoformat()}/E_step/"
        f"{start['scan_title']}-{start['scan_id']}-{start['operator']}-{dt.time().strftime('%H-%M-%S')}-{scan_iter}.cvs"
    )
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, "wt") as output_file:
        output_file.write(pprint.pformat(file_head, width=100))
        output_file.write("\n")
        output_file.write("\n")
        output_file.write("\n")

    df.to_csv(filepath, header=True, index=False, mode="a")
    print(f"Data exported to {filepath}")


def export_E_fly_smart(scanID=-1):
    run = tiled_reading_client[scanID]
    start = run.start
    element = start["user_input"]["element"]
    edge = start["user_input"]["edge"]
    roi = element_to_roi_smart[element.lower()+"_"+edge.lower()]
    d = run["primary"]["data"]["fluor"].read()
    If = np.sum(d[:, :, :, roi[0] : roi[0] + roi[1]], axis=-1)
    I_TEY = run["primary"]["data"]["fbratio"].read()
    E = run["energy_bins"]["data"]["E_centers"].read()[0]
    I0 = run["primary"]["data"]["I0"].read()[0]
    It = run["primary"]["data"]["It"].read()[0]
    # I_sclr_S = h.table()['S']
    Dwell_time = run["primary"]["data"]["dwell_time"].read()[0]
    dt = datetime.datetime.fromtimestamp(start["time"])

    file_head = {
        "beamline_id": "TES/8-BM of NSLS-II",
        "operator": start["operator"],
        "plan_name": start["plan_name"],
        "scan_id": start["scan_id"],
        "scan_title": start["scan_title"],
        "time": f"{dt.date().isoformat()} {dt.time().isoformat()}",
        "uid": start["uid"],
        "user_input": start["user_input"],
        "derived_input": start["derived_input"],
    }

    for ii in range(If.shape[0]):
        print("If.shape[2]=", If.shape[2])
        if If.shape[2] == 1:
            df = pd.DataFrame(
                {
                    "#Energy": E,
                    "Dwell_time": Dwell_time[ii + 1],
                    "I0": I0[ii + 1],
                    "I_TEY": I_TEY[ii + 1],
                    "If_CH1": If[ii, :, 0],
                    "If_CH2": If[ii, :, 1],
                    "If_CH3": If[ii, :, 2],
                    "If_CH4": If[ii, :, 3],
                    "It": It[ii + 1],
                }
            )
        else:
            df = pd.DataFrame(
                {
                    "#Energy": E,
                    "Dwell_time": Dwell_time[ii + 1],
                    "I0": I0[ii + 1],
                    "I_TEY": I_TEY[ii + 1],
                    "If_CH1": If[ii, :, 0],
                    "If_CH2": If[ii, :, 1],
                    "If_CH3": If[ii, :, 2],
                    "If_CH4": If[ii, :, 3],
                    "It": It[ii + 1],
                }
            )

        filepath = os.path.expanduser(
            f"~/Users/Data/{start['operator']}/{dt.date().isoformat()}/E_fly/"
            f"{start['scan_title']}-{start['scan_id']}-{start['operator']}-{dt.time().strftime('%H-%M-%S')}-{ii}.dat"
        )
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wt") as output_file:
            output_file.write(pprint.pformat(file_head, width=100))
            output_file.write("\n")
            output_file.write("\n")
            output_file.write("\n")

        df.to_csv(filepath, header=True, index=False, mode="a")
        print(f"Data exported to {filepath}")

        filepath = os.path.expanduser(
            f"/nsls2/data/tes/legacy/usersdata/Data/{start['operator']}/{dt.date().isoformat()}/E_fly/"
            f"{start['scan_title']}-{start['scan_id']}-{start['operator']}-{dt.time().strftime('%H-%M-%S')}-{ii}.dat"
        )
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wt") as output_file:
            output_file.write(pprint.pformat(file_head, width=100))
            output_file.write("\n")
            output_file.write("\n")
            output_file.write("\n")

        df.to_csv(filepath, header=True, index=False, mode="a")
        print(f"Data exported to {filepath}")

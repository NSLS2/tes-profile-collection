print(f"Loading {__file__!r} ...")

from bluesky.suspenders import SuspendFloor, SuspendBoolHigh, SuspendCeil

#ring_suspender = SuspendFloor(ring_curr, 190, resume_thresh=400, sleep=300)#,
                              #post_plan=beamline_align_v3_for_suspenders)

#shutterb_suspender = SuspendBoolHigh(EpicsSignalRO(shutterb.status.pvname), sleep=300)#,
									 #post_plan=beamline_align_v3_for_suspenders)

# Is this the right PV???
#fe_shut_suspender = SuspendBoolHigh(EpicsSignal('XF:02ID-PPS{Sh:FE}Pos-Sts'), sleep=300)
#fe_shut_suspender = SuspendBoolHigh(EpicsSignal('XF:02ID-PPS{Sh:FE}Pos-Sts'), sleep=10*60)

## It needs:
## RE.install_suspender(test_shutsusp)
## RE.remove_suspender(test_shutsusp)

#RE.install_suspender(ring_suspender)
#RE.install_suspender(fe_shut_suspender)
#RE.install_suspender(shutterb_suspender)


ring_current = EpicsSignal('SR:OPS-BI{DCCT:1}I:Real-I')
sus = SuspendFloor(ring_current, 100, resume_thresh=348, sleep=600)
RE.install_suspender(sus)

absorber_pos = EpicsSignal( 'XF:11BMB-ES{SM:1-Ax:ArmR}Mtr.RBV')
sus_abs_low = SuspendFloor(absorber_pos, -56, resume_thresh=-55)
sus_abs_hi = SuspendCeil(absorber_pos, -54, resume_thresh=-55)
RE.install_suspender(sus_abs_low)
RE.install_suspender(sus_abs_hi)



############################

ring_suspender = SuspendFloor(ring_current, 50, resume_thresh=399, sleep=60)
#                              post_plan=beamline_align_suspenders)
# ring_current, 50, resume_thresh=399, sleep=60

solenoid_v_suspenderCeil = SuspendCeil(solenoid_v, 0.3, resume_thresh = 0.1, sleep = 2,
                                       )
solenoid_v_suspenderFloor = SuspendFloor(solenoid_v, -0.3, resume_thresh = -0.1, sleep = 2,
                                       )

I0_suspender = SuspendFloor(I0, 0.04, resume_thresh= 0.05, sleep = 2)
RE.install_suspender(ring_suspender)
RE.install_suspender(I0_suspender)
#RE.install_suspender(solenoid_v_suspenderCeil)
#RE.install_suspender(solenoid_v_suspenderFloor)
"""
if not auto_alignment_mode():
    print("Installing I0_suspenderFloor...")
    RE.install_suspender(I0_suspenderFloor)
else:
    print("Not installing I0_suspenderFloor.")

print("\nRE.suspenders:")
for s in RE.suspenders:
    print(f"  - {s}")
"""
#####################################

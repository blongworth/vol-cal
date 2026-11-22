# Enable a second USB serial port ("data") for the vol-cal protocol, so the
# REPL/console port never mixes with it. Takes effect after a hard reset
# (unplug/replug or the reset button), not on soft reload.
import usb_cdc

usb_cdc.enable(console=True, data=True)

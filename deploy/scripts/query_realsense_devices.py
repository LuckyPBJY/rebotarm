"""Read SDK device identities and color profiles. Never starts streams or motors."""
import json
import pyrealsense2 as rs


def query():
    rows=[]
    for dev in rs.context().query_devices():
        def info(key):
            return dev.get_info(key) if dev.supports(key) else None
        profiles=[]
        for sensor in dev.query_sensors():
            for profile in sensor.get_stream_profiles():
                if profile.stream_type()==rs.stream.color and profile.is_video_stream_profile():
                    v=profile.as_video_stream_profile()
                    profiles.append(dict(width=v.width(),height=v.height(),fps=v.fps(),format=str(profile.format())))
        rows.append(dict(name=info(rs.camera_info.name),serial=info(rs.camera_info.serial_number),
            asic_serial=info(rs.camera_info.asic_serial_number),usb_type=info(rs.camera_info.usb_type_descriptor),
            color_profiles=profiles))
    return rows


if __name__=='__main__':
    print(json.dumps(query()))

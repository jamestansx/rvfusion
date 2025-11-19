#!/bin/sh

set -xe

RTSP_URL="rtsp://admin:Admin123@192.168.1.190:554/main"

TS=$(date +%Y%m%dT%H%M%S-%6NZ)
ffmpeg -hide_banner -y -loglevel error \
        -rtsp_transport tcp \
        -fflags nobuffer+genpts \
        -flags low_delay \
        -use_wallclock_as_timestamps 1 \
        -i $RTSP_URL \
        -avioflags direct \
        -vcodec copy -acodec copy \
        -f segment -reset_timestamps 1 \
        -segment_time 900 -segment_format mkv \
        -segment_atclocktime 1 \
        ${TS}_part%03d.mkv
        # %Y%m%dT%H%M%S.mkv
        # -fflags discardcorrupt \

# Draw timestamp in video
# ffmpeg -i "./20251030T151546.mkv" -filter:v "drawtext=text='%{pts\:hms}': x=(w-tw)/2: y=h-(2*lh): fontcolor=white: box=1: boxcolor=0x00000000@1: fontsize=(h/6)" "output2.mp4"

# https://superuser.com/questions/1444989/extracting-frame-timestamp-pts-and-seting-it-as-a-file-name

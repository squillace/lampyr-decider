# syntax=docker/dockerfile:1
# Final image packaging; identical to Lampyr's standalone examples. `ly build` supplies
# kernel, snapshot and metadata.json from the rootfs built by Dockerfile.rootfs.
FROM scratch
WORKDIR /
COPY kernel /unikernel/kernel
COPY snapshot /unikernel/snapshot
COPY metadata.json /artifact/
ENTRYPOINT ["/server.py"]

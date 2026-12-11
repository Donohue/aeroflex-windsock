# Live forecast job (scripts/live_job.py), run hourly on Fargate (infra/terraform/live).
# Built by CodeBuild from a git archive of the repo, with the HRRR static GRIB added
# under data/raw/hrrr/ (infra/live/buildspec.yml). The model is fetched from S3 at run
# time, so a new model needs no rebuild.
FROM public.ecr.aws/docker/library/python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY infra/live/requirements.txt /tmp/requirements.txt
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt \
 && python -c "import torch, eccodes, netCDF4, metnet3_pytorch; print('ok', torch.__version__)"
WORKDIR /app
COPY config config
COPY windsock windsock
COPY scripts scripts
COPY data/raw/hrrr/hrrr_20230115T00_static.grib2 data/raw/hrrr/
ENTRYPOINT ["python", "scripts/live_job.py"]

import tensorboardX
import logging
import shutil
import os
import numpy as np
import sys
import json5 as json
import csv

class Logger():
    def __init__(self, experiment_id, env_name, alg_name, seed, log_time, params, log_dir = "./log", resume = False):

        self.logger = logging.getLogger("{}_{}_{}_{}".format(experiment_id,env_name,alg_name,str(seed)))

        self.logger.handlers = []
        self.logger.propagate = False
        sh = logging.StreamHandler(sys.stdout)
        format = "%(asctime)s %(threadName)s %(levelname)s: %(message)s"
        formatter = logging.Formatter(format)
        sh.setFormatter(formatter)
        sh.setLevel(logging.INFO)
        self.logger.addHandler( sh )
        self.logger.setLevel(logging.INFO)

        work_dir = os.path.join( log_dir, experiment_id, alg_name, log_time + '-' + str(seed) )
        self.work_dir = work_dir
        if os.path.exists( work_dir ) and not resume:
            shutil.rmtree(work_dir)
        os.makedirs(work_dir, exist_ok=True)
        self.tf_writer = tensorboardX.SummaryWriter(work_dir)

        self.csv_file_path = os.path.join(work_dir, 'log.csv')
        if resume and os.path.exists(self.csv_file_path):
            try:
                with open(self.csv_file_path, newline="") as f:
                    self.csv_titles = next(csv.reader(f))
            except Exception:
                pass

        self.update_count = 0
        self.stored_infos = {}
        self.global_count =0

        with open( os.path.join(work_dir, 'params.json'), 'w' ) as output_param:
            json.dump( params, output_param, indent = 2 )

        self.logger.info("Experiment Name:{}".format(experiment_id))
        self.logger.info(
            json.dumps(params, indent = 2 )
        )

    def log(self, info):
        self.logger.info(info)

    def add_update_info(self, infos):

        for info in infos:
            self.stored_infos[info] = infos[info]
            
        self.update_count += 1
    
    def add_epoch_info(self, epoch_num, total_frames, total_time, infos, csv_write=True):
        import numbers

        def _is_number(x):
            try:
                return isinstance(x, numbers.Number)
            except Exception:
                return False

        def _fmt(v):
            return f"{float(v):.5f}" if _is_number(v) else str(v)

        if csv_write:
            if epoch_num == 0 or not hasattr(self, "csv_titles"):
                self.csv_titles = ["EPOCH", "Time Consumed", "Total Frames"]
                csv_values = [epoch_num, total_time, total_frames]
                header_already_written = False
            else:
                csv_values = [epoch_num, total_time, total_frames] + [""] * (len(self.csv_titles) - 3)
                header_already_written = True
        else:
            csv_values = None
            header_already_written = True

        self.logger.info(f"EPOCH:{epoch_num}")

        def _ensure_title_and_extend_row(key: str):
            if not csv_write:
                return
            if key not in self.csv_titles:
                self.csv_titles.append(key)
                csv_values.append("")

        for key, val in (infos or {}).items():
            self.tf_writer.add_scalar(key, val, total_frames)
            if csv_write:
                _ensure_title_and_extend_row(key)
                csv_values[self.csv_titles.index(key)] = _fmt(val)

        for key, val in (self.stored_infos or {}).items():
            self.tf_writer.add_scalar(key, val, total_frames)
            if csv_write:
                _ensure_title_and_extend_row(key)
                csv_values[self.csv_titles.index(key)] = _fmt(val)

        self.global_count += 1
        self.stored_infos = {}

        if csv_write:
            write_header_now = (epoch_num == 0)
            with open(self.csv_file_path, "a", newline="") as f:
                self.csv_writer = csv.writer(f)
                if write_header_now:
                    self.csv_writer.writerow(self.csv_titles)
                self.csv_writer.writerow(csv_values)
    
    def log_reset_task_num(self, reset_num, step):
        with open( os.path.join(self.work_dir, 'reset_cnt.txt'), 'a' ) as f:
            f.write(str(step) + ": " + str(reset_num) + "\n")
    
    def close(self):
        self.tf_writer.close()


class EvalLogger():
    def __init__(self, experiment_id, env_name, alg_name, seed, log_time, log_dir = "./log", resume = False):

        self.logger = logging.getLogger("{}_{}_{}_{}".format(experiment_id,env_name,alg_name,str(seed)))

        self.logger.handlers = []
        self.logger.propagate = False
        sh = logging.StreamHandler(sys.stdout)
        format = "%(asctime)s %(threadName)s %(levelname)s: %(message)s"
        formatter = logging.Formatter(format)
        sh.setFormatter(formatter)
        sh.setLevel(logging.INFO)
        self.logger.addHandler( sh )
        self.logger.setLevel(logging.INFO)

        work_dir = os.path.join( log_dir, experiment_id, alg_name, log_time + '-' + str(seed))
        self.work_dir = work_dir
        os.makedirs(work_dir, exist_ok=True)
        self.tf_writer = tensorboardX.SummaryWriter(work_dir)

        self.csv_file_path = os.path.join(work_dir, 'test_log.csv')
        if resume and os.path.exists(self.csv_file_path):
            try:
                with open(self.csv_file_path, newline="") as f:
                    self.csv_titles = next(csv.reader(f))
            except Exception:
                pass

        self.update_count = 0
        self.stored_infos = {}

    def log(self, info):
        self.logger.info(info)

    def add_update_info(self, infos):
        for info in infos:
            self.stored_infos[info] = infos[info]
            
        self.update_count += 1
    
    def add_epoch_eval_info(self, epoch_num, total_frames, total_time, infos, csv_write=True):
        if csv_write:
            need_header = (not os.path.exists(self.csv_file_path)) or \
                          (os.path.getsize(self.csv_file_path) == 0)
            if need_header or not hasattr(self, "csv_titles"):
                self.csv_titles = ["EPOCH", "Time Consumed", "Total Frames"]
            csv_values = [epoch_num, total_time, total_frames] + [""] * (len(self.csv_titles) - 3)

        self.logger.info("EPOCH Test:{}".format(epoch_num))
        # self.logger.info("Time Consumed Test:{}s".format(total_time))
        # self.logger.info("Total Frames:{}s".format(total_frames))
        
        def _set_val(key, val):
            if key not in self.csv_titles:
                self.csv_titles.append(key)
                csv_values.append("")
            csv_values[self.csv_titles.index(key)] = "{:.5f}".format(val)

        for info in infos:
            self.tf_writer.add_scalar(info, infos[info], total_frames)
            if csv_write:
                _set_val(info, infos[info])

        for info in self.stored_infos:
            self.tf_writer.add_scalar(info, self.stored_infos[info], total_frames)
            if csv_write:
                _set_val(info, self.stored_infos[info])
        
        self.stored_infos = {}
        if csv_write:
            with open(self.csv_file_path, 'a') as f:
                self.csv_writer = csv.writer(f)
                if need_header:
                    self.csv_writer.writerow(self.csv_titles)
                self.csv_writer.writerow(csv_values)
    
    def close(self):
        self.tf_writer.close()
    

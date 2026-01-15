import os
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
import sys
sys.path.append("/home/gabriel/time_video_understand/Video-RAG-master/LLaVA-NeXT")
import requests
from PIL import Image
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IGNORE_INDEX
from llava.conversation import conv_templates, SeparatorStyle
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration, CLIPProcessor, CLIPModel, WhisperForConditionalGeneration, WhisperProcessor
import copy
from decord import VideoReader, cpu
import numpy as np
import json
from tqdm import tqdm
import os
import easyocr
from tools.rag_retriever_dynamic import retrieve_documents_with_dynamic
import re
import ast
import socket
import pickle
from tools.filter_keywords import filter_keywords
from tools.scene_graph import generate_scene_graph_description
import torchaudio, ffmpeg
import time
import pysubs2
import math
import string

device = "cuda"
max_frames_num = 64
bound_and_bbox = [1, 1] # use_bnd, use_bbox
mm_switches = [1, 1, 1, 1] # vlm_desc, asr_text, ocr_texts, det_texts
# mm_switches = [0, 0, 0, 0] # vlm_desc, asr_text, ocr_texts, det_texts

qavil_json = "/home/gabriel/time_video_understand/QAViL/RLTS/videomme/qwen3-14b_pick/scene20s_mminfos(max30s)/bgem3_pick_bbox/thr0.5_2det.json"
mm_infos_dir = "/home/gabriel/time_video_understand/QAViL/mminfos/videomme/scenes20s/clips_all_mminfos"

data_path = "/home/gabriel/datasets/Video-MME/data"

# rlts_path
json_file = f"/home/gabriel/time_video_understand/Video-RAG-master/evals/results/llava-video/videomme/qavil{bound_and_bbox}_mminfos{mm_switches}.json"
os.makedirs(os.path.dirname(json_file), exist_ok=True)



tokenizer, model, image_processor, max_length = load_pretrained_model(
    "/home/gabriel/checkpoints/LLaVA-Video-7B-Qwen2", 
    None, 
    "llava_qwen", 
    torch_dtype="bfloat16", 
    device_map=device)  # Add any other thing you want to pass in llava_model_args
model.eval()
conv_template = "qwen_1_5"  # Make sure you use correct chat template for different models




# def process_video(video_path, max_frames_num, fps=1, force_sample=False, bound = None, bbox = None):
#     if max_frames_num == 0:
#         return np.zeros((1, 336, 336, 3))
#     vr = VideoReader(video_path, ctx=cpu(),num_threads=1)
#     total_frame_num = len(vr)
#     video_time = total_frame_num / vr.get_avg_fps()
#     fps = round(vr.get_avg_fps()/fps)
#     frame_idx = [i for i in range(0, len(vr), fps)]
#     frame_time = [i/fps for i in frame_idx]
#     if len(frame_idx) > max_frames_num or force_sample:
#         sample_fps = max_frames_num
#         uniform_sampled_frames = np.linspace(0, total_frame_num - 1, sample_fps, dtype=int)
#         frame_idx = uniform_sampled_frames.tolist()
#         frame_time = [i/vr.get_avg_fps() for i in frame_idx]
#     frame_time = ",".join([f"{i:.2f}s" for i in frame_time])
#     spare_frames = vr.get_batch(frame_idx).asnumpy()
#     return spare_frames, frame_time, video_time





# vlm description of clips
def clips_descs_template(list):
    clips_infos = '' 
    for clip in list:
        clip_info = f"{clip['vlm_desc']}\n"
        clips_infos += clip_info
    return clips_infos

# ASR Text of clips
def clips_asrs_template(list):
    clips_infos = '' 
    for clip in list:
        clip_info = " ".join(clip['asr_text']) if clip['asr_text'] else ''
        clips_infos += clip_info + '\n'
    return clips_infos

# OCR Texts of clips
def clips_ocrs_template(list):
    clips_infos = '' 
    for clip in list:
        clip_info = ", ".join([o['ocr_text'] for o in clip['ocr_texts']]) if clip['ocr_texts'] else ''
        clips_infos += clip_info + '\n'
    return clips_infos

def clean_tag(tag):
    if not isinstance(tag, str):
        return ""
    cleaned = tag.translate(str.maketrans('', '', string.punctuation))
    
    cleaned = cleaned.strip().lower()
    return cleaned


def deduplicate_tags_across_images(images_data):
    seen = set()
    ordered_unique_tags = []  # 保留顺序
    for img in images_data:
        for tag in img.get("tags", []):
            clean = clean_tag(tag)
            if clean and clean not in seen:
                seen.add(clean)
                ordered_unique_tags.append(tag)  # 保留原始 tag（带原始大小写/标点）
                # 或者 append(clean) 如果你想要干净版本
    return ordered_unique_tags


# DET Texts of clips
def clips_tags_template(list):
    clips_infos = '' 
    for clip in list:
        dedup_tags_list = deduplicate_tags_across_images(clip['tags_and_detections'])
        clip_info = ", ".join(dedup_tags_list) if dedup_tags_list else "None"
        clips_infos += clip_info + '\n'
    return clips_infos


def deduplicate_objs_across_images(images_data):
    seen = set()
    ordered_unique_tags = []  # 保留顺序
    for img in images_data:
        for obj in img.get("obj_text", []):
            clean = clean_tag(obj)
            if clean and clean not in seen:
                seen.add(clean)
                ordered_unique_tags.append(obj)  # 保留原始 tag（带原始大小写/标点）
                # 或者 append(clean) 如果你想要干净版本
    return ordered_unique_tags

def clips_sel_objs_template(objs_dict, all_bboxs, vid_resolution):
    clips_infos = '' 
    W, H = vid_resolution
    if all_bboxs is None:
        width, height = W, H
        org_point = [0,0]
    else:
        x1, y1, x2, y2 = all_bboxs
        x1 = max(0, math.floor(x1))
        y1 = max(0, math.floor(y1))
        x2 = min(W, math.ceil(x2))
        y2 = min(H, math.ceil(y2))
        width, height = x2 - x1, y2 - y1
        org_point = [x1,y1]

    for obj_name, bbox in objs_dict.items():
        # === 计算相对坐标（比例化） ===
        x1, y1, x2, y2 = bbox
        x1 = x1 - org_point[0]
        y1 = y1 - org_point[1]
        x2 = x2 - org_point[0]
        y2 = y2 - org_point[1]
        rel_x1, rel_y1, rel_x2, rel_y2 = x1 / width, y1 / height, x2 / width, y2 / height
        rel_w, rel_h = rel_x2 - rel_x1, rel_y2 - rel_y1
        center_x, center_y = (rel_x1 + rel_x2) / 2, (rel_y1 + rel_y2) / 2
        position_text = describe_position(center_x, center_y)
        scale_text = describe_scale(rel_w, rel_h)

        # === 相对时空位置自然语言提示 ===
        obj_txt = f"{obj_name}: appearing in {scale_text} located in {position_text} of the video clip."
        clips_infos += obj_txt + '\n'
    return clips_infos





def ratio_to_text(r):
    """
    将相对位置映射为更自然的语义表达。
    """
    if r <= 0.05:
        return "the opening moments (first 5%)"
    elif r <= 0.15:
        return "the very beginning (around the first tenth)"
    elif r <= 0.3:
        return "the early part (around the first quarter)"
    elif r <= 0.45:
        return "the early-middle section"
    elif r <= 0.55:
        return "the middle section (around the midpoint)"
    elif r <= 0.7:
        return "the late-middle part"
    elif r <= 0.85:
        return "the later part (around the final quarter)"
    elif r <= 0.95:
        return "the closing section (near the end)"
    else:
        return "the very end (final moments)"

def span_to_text(span_ratio):
    """
    根据片段所占比例描述它是短片段、较长片段还是跨越性片段。
    """
    if span_ratio < 0.05:
        return "a brief clip"
    elif span_ratio < 0.15:
        return "a short segment"
    elif span_ratio < 0.35:
        return "a medium-length portion"
    elif span_ratio < 0.6:
        return "a relatively long segment"
    else:
        return "a long continuous section"

# === 空间方位描述 ===
def describe_position(cx, cy):
    if cy < 0.33:
        vert = "upper"
    elif cy < 0.66:
        vert = "middle"
    else:
        vert = "lower"

    if cx < 0.33:
        horiz = "left"
    elif cx < 0.66:
        horiz = "center"
    else:
        horiz = "right"

    # 组合描述
    if vert == "middle" and horiz == "center":
        return "the center region"
    return f"the {vert}-{horiz} part"

# === 尺寸描述 ===
def describe_scale(w, h):
    area = w * h
    if area < 0.05:
        return "a small region"
    elif area < 0.2:
        return "a moderately sized region"
    elif area < 0.5:
        return "a large region"
    else:
        return "most of the frame"




def process_video(
    video_path,
    max_frames_num,
    fps=1,
    force_sample=False,
    bound=None,   # [t_start, t_end] in seconds (float, possibly invalid)
    bbox=None     # [x1, y1, x2, y2] in pixels (float, possibly invalid)
):
    if max_frames_num == 0:
        return np.zeros((1, 336, 336, 3)), "", 0.0

    vr = VideoReader(video_path, ctx=cpu(), num_threads=1)
    total_frame_num = len(vr)
    avg_fps = vr.get_avg_fps()
    video_time = total_frame_num / avg_fps

    if bound is not None and len(bound) == 2:
        t_start, t_end = float(bound[0]), float(bound[1])
        # clamp 到合法时间轴
        t_start = max(0.0, t_start)
        t_end = min(video_time, t_end)
        # 若非法（重合 / 反序），直接 fallback 到全视频
        if t_end <= t_start:
            start_frame = 0
            end_frame = total_frame_num - 1
        else:
            start_frame = max(int(np.floor(t_start * avg_fps)), 0)
            end_frame = min(int(np.ceil(t_end * avg_fps)), total_frame_num - 1)
    else:
        start_frame = 0
        end_frame = total_frame_num - 1

    # 再次 clamp frame index
    start_frame = max(0, min(total_frame_num - 1, start_frame))
    end_frame = max(start_frame, min(total_frame_num - 1, end_frame))

    stride = max(1, round(avg_fps / fps))
    frame_idx = list(range(start_frame, end_frame + 1, stride)) # 默认一秒一帧

    if len(frame_idx) > max_frames_num or force_sample:
        frame_idx = np.linspace(
            start_frame,
            end_frame,
            max_frames_num,
            dtype=int
        ).tolist()

    frame_time_list = [i / avg_fps for i in frame_idx]
    frame_time = ",".join([f"{t:.2f}s" for t in frame_time_list])

    frames = vr.get_batch(frame_idx).asnumpy()  # (T, H, W, 3)
    T, H, W, _ = frames.shape

    if bbox is not None and len(bbox) == 4:
        x1, y1, x2, y2 = map(float, bbox)
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        # clamp 到图像范围
        x1 = int(np.floor(max(0, x1)))
        y1 = int(np.floor(max(0, y1)))
        x2 = int(np.ceil(min(W, x2)))
        y2 = int(np.ceil(min(H, y2)))

        if x2 > x1 and y2 > y1:
            frames = frames[:, y1:y2, x1:x2, :]

    return frames, frame_time, video_time




def llava_inference(qs, video):
    if video is not None:
        time_instruciton = f"The video lasts for {video_time:.2f} seconds, and {len(video[0])} frames are uniformly sampled from it. These frames are located at {frame_time}.Please answer the following questions related to this video."
        question = DEFAULT_IMAGE_TOKEN + f"{time_instruciton}\n" + qs
    else:
        question = qs
    conv = copy.deepcopy(conv_templates[conv_template])
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)
    prompt_question = conv.get_prompt()
    input_ids = tokenizer_image_token(prompt_question, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)
    text_tokens = input_ids.shape[1]

    if video is not None:
        cont, all_tokens = model.generate(
            input_ids,
            images=video,
            modalities= ["video"],
            do_sample=False,
            temperature=0,
            max_new_tokens=16,
            top_p=1.0,
            num_beams=1
        )
    else:
        cont, all_tokens = model.generate(
            input_ids,
            images=video,
            modalities= ["video"],
            do_sample=False,
            temperature=0,
            max_new_tokens=4096,
        )
    
    text_outputs = tokenizer.batch_decode(cont, skip_special_tokens=True)[0].strip()
    return text_outputs, [all_tokens, all_tokens - text_tokens]

rep_list = []
print(f"---------------Frames: {max_frames_num}-----------------")




with open(qavil_json, 'r', encoding='utf-8') as file:
    mme_data = json.load(file)

if os.path.exists(json_file):
    with open(json_file, 'r', encoding='utf-8') as file:
        rep_list = json.load(file)

index = len(rep_list)
for item in tqdm(mme_data[index:], desc="Processing items"):
    video_path = os.path.join(data_path, item['videoID'] + ".mp4")
    content = item.copy()
    video_name = item['videoID']
    video_clips_descs_pth = os.path.join(mm_infos_dir, f"{video_name}_collated.json")
    with open(video_clips_descs_pth, "r", encoding="utf-8") as f:
        clips = json.load(f)

    for q_num, question in enumerate(content['questions']):
        selected_clips = question["selected_clips"]
        selected_infos = [
            {
                "vlm_desc": clips[i-1]["vlm_description"],
                "asr_text": clips[i-1]["asr_text"],
                "ocr_texts": clips[i-1]["ocr_texts"],
                "detr_detections": clips[i-1]["detr_detections"],
                # "tags_and_detections": clips[i-1]["tags_and_detections"]
            }
            for i in selected_clips
            if 1 <= i <= len(clips)
        ]


        qs = ""    
        if bound_and_bbox[0]: # use_bnd
            bnd = question["bound"]
            start_ratio = bnd[0] / item['video_duration']
            end_ratio = bnd[1] / item['video_duration']
            mid_ratio = (start_ratio + end_ratio) / 2
            clip_ratio = (end_ratio - start_ratio)  # clip 占整个视频的比例
            clip_ratio = min(max(clip_ratio, 0.0), 1.0)

            # 绝对时间
            # pre_pmt = (
            #     "You are given a question that was originally created based on the entire video.\n"
            #     f"Full video time range: 0s – {data_sample['video_duration']}s\n"  
            #     f"You will only be given a selected clip from this video: {bnd[0]}s – {bnd[1]}s\n"
            #     "This selected clip contains all the necessary information to answer the question.\n\n"  
            # )

            segment_position = ratio_to_text(mid_ratio)
            segment_length = span_to_text(clip_ratio)
            pre_pmt = (
                "You are given a question that was originally created based on the entire video.\n"
                f"The full video duration is {item['video_duration']:.1f} seconds.\n"
                f"You will only be given {segment_length} corresponding roughly to {segment_position} of the full video.\n"
                "This selected clip contains all the necessary information to answer the question.\n\n"
            )

            # bbox必须在bound基础上加
            if bound_and_bbox[1]: # use_bbox
                bbox = question["bbox"]["all_bbox"]
                if bbox is not None:
                    # === 计算相对坐标（比例化） ===
                    W, H = item['video_resolution']
                    x1, y1, x2, y2 = bbox
                    rel_x1, rel_y1, rel_x2, rel_y2 = x1 / W, y1 / H, x2 / W, y2 / H
                    rel_w, rel_h = rel_x2 - rel_x1, rel_y2 - rel_y1
                    center_x, center_y = (rel_x1 + rel_x2) / 2, (rel_y1 + rel_y2) / 2
                    position_text = describe_position(center_x, center_y)
                    scale_text = describe_scale(rel_w, rel_h)
                    spatial_ratio = min(max(rel_w * rel_h, 0.0), 1.0)


                    # === 相对时空位置自然语言提示 ===
                    pre_pmt = (
                        "You are given a question that was originally created based on the entire video.\n"
                        f"The full video duration is {item['video_duration']:.1f} seconds, "
                        f"and the original resolution is {W}x{H} (width × height).\n\n"
                        f"For this task, you will only see a selected spatio-temporal clip:\n"
                        f"- Time range: {segment_length} corresponding roughly to {segment_position} of the full video.\n"
                        f"- Spatial region: {scale_text} located in {position_text} of the full video.\n\n"
                        "This clip has been carefully trimmed to contain all the necessary information.\n\n"
                    )

                    # # 绝对位置描述
                    # pre_pmt = (
                    #     "You are given a question that was originally created based on the entire video.\n"
                    #     f"The full video duration is 0s – {data_sample['video_duration']}s, "
                    #     f"and the original video resolution is {data_sample['video_resolution'][0]}x{data_sample['video_resolution'][1]} (W x H).\n\n"
                    #     f"For this task, you will only see a selected spatio-temporal clip:\n"
                    #     f"- Time range: {bnd[0]}s – {bnd[1]}s\n"
                    #     f"- Spatial region: bounding box {bbox} (format: [x1, y1, x2, y2], coordinates in original resolution)\n\n"
                    #     "This clip has been carefully trimmed to contain all the necessary information \n\n"
                    # )


        if mm_switches[0]: # vlm_desc
            qs +=  "Here is some visual descriptive information (given in chronological order of the video) about this clip for your reference to assist you in answering:\n"
            qs += clips_descs_template(selected_infos) + '\n'
        if mm_switches[1]: # asr_text
            qs +=  "Here is some speech transcript information (given in chronological order of the video) about this clip for your reference to assist you in answering:\n"
            qs += clips_asrs_template(selected_infos) + '\n'
        if mm_switches[2]: # ocr_texts
            qs +=  "Here is some on-screen text information (given in chronological order of the video) about this clip for your reference to assist you in answering:\n"
            qs += clips_ocrs_template(selected_infos) + '\n'
        if mm_switches[3]: # sel_det_texts
            qs +=  "Here are some detected objects (along with their location information) about this clip for your reference to assist you in answering:\n"
            # sel_clips_dets_list.append(clips_tags_template(selected_infos))
            sel_objs_dict = question["bbox"]["detailed_info"]
            all_bboxs = question["bbox"]["all_bbox"]
            vid_resolution = item['video_resolution']
            qs += clips_sel_objs_template(sel_objs_dict, all_bboxs, vid_resolution) + '\n'

        qs += "Select the best answer to the following multiple-choice question based on the video and the information (if given). Respond with only the letter (A, B, C, or D) of the correct option. Question: " + question['question'] + '\n' + " ".join(question['options']) + '\nThe best answer is:'
        qs = pre_pmt + qs




        io_time_start = time.time()
        bound = None
        bbox = None
        if bound_and_bbox[0]: # use_bnd
            bound = question["bound"]
        if bound_and_bbox[1]: # use_bbox
            bbox = question["bbox"]["all_bbox"]
        frames, frame_time, video_time = process_video(video_path, max_frames_num, 1, force_sample=True,
                                                       bound=bound,
                                                       bbox=bbox)
        io_time_end = time.time()
        io_time = io_time_end - io_time_start

        raw_video = [f for f in frames]
        prepro_time_start = time.time()
        # video = image_processor.preprocess(frames, return_tensors="pt")["pixel_values"].cuda().bfloat16()
        video = image_processor.preprocess(frames, return_tensors="pt")["pixel_values"].to(device).bfloat16()
        prepro_time_end = time.time()
        prepro_time = prepro_time_end - prepro_time_start
        
        video = [video]

        infer_st_time = time.time()


        res, token_num = llava_inference(qs, video)
        infer_end_time = time.time()
        question['response'] = res
        question['token_num'] = token_num
        question['infer_time'] = infer_end_time - infer_st_time
        question.pop('relevant_objects', None)
        question.pop('relevant_objects', None)
        question['all_bbox'] = question['bbox']['all_bbox'] if 'bbox' in question else None
        question.pop('bbox', None)
        question['io_time'] = io_time
        question['prepro_time'] = prepro_time

    rep_list.append(content)

    with open(json_file, "w", encoding='utf-8') as file:
        json.dump(rep_list, file, ensure_ascii=False, indent=4)

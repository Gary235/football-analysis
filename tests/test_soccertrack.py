import json

import numpy as np

from footballvision.soccertrack import (centre_to_topleft, gsr_to_arrays, iter_gsr, load_mot, normalise_object, parse_frame,
                                        pitch_lines_to_pixels)

OBJ = {"id": "390500000101", "image_id": "3905000001", "track_id": 1, "supercategory": "object", "category_id": 2,
       "attributes": {"role": "goalkeeper", "jersey": "12", "team": "left", "player_id": 476352},
       "bbox_image": {"x": 995, "y": 253, "x_center": "1020.5", "y_center": "273.0", "w": 51, "h": 39},
       "bbox_pitch": {"x_bottom_left": "-39.9", "y_bottom_left": "-1.36", "x_bottom_right": "-39.9", "y_bottom_right": "-1.36",
                      "x_bottom_middle": "-39.9", "y_bottom_middle": "-1.36"}}


def test_parse_frame_string_ids():
    assert parse_frame("3905067650") == 67650
    assert parse_frame("3905000001") == 1


def test_normalise_nested_attributes_and_string_numbers():
    o = normalise_object(OBJ)
    assert (o.frame, o.track_id, o.role, o.team, o.jersey, o.player_id) == (1, 1, "goalkeeper", "left", 12, 476352)
    assert (o.x, o.y, o.w, o.h) == (995, 253, 51, 39) and (o.px, o.py) == (-39.9, -1.36)


def test_degenerate_triplet_uses_middle_only():
    r = json.loads(json.dumps(OBJ))
    r["bbox_pitch"].update(x_bottom_left="999", x_bottom_right="-999")  # garbage in the unused corners must be ignored
    assert normalise_object(r).px == -39.9


def test_placeholder_pitch_and_camera_records_are_skipped():
    ph = json.loads(json.dumps(OBJ)); ph["bbox_pitch"] = {k: None for k in ph["bbox_pitch"]}
    assert normalise_object(ph) is None
    assert normalise_object({"supercategory": "pitch", "image_id": "1", "lines": {}}) is None
    assert normalise_object({"supercategory": "camera", "image_id": "1"}) is None


def test_null_or_missing_jersey_and_flat_documented_schema():
    r = json.loads(json.dumps(OBJ)); r["attributes"]["jersey"] = None
    assert normalise_object(r).jersey is None
    flat = {"image_id": 7, "track_id": 3, "role": "referee", "jersey_number": None, "team_side": None, "bbox_image": [1, 2, 3, 4], "bbox_pitch": [10.0, 5.0, 1, 1]}
    o = normalise_object(flat)
    assert (o.role, o.team, o.jersey, o.w, o.px, o.py) == ("referee", None, None, 3, 10.0, 5.0)


def test_streaming_file_with_coco_object_layout(tmp_path):
    doc = {"info": {"id": 905, "width": 3840}, "images": [{"image_id": "3905000001", "width": 3840, "height": 1504}],
           "annotations": [OBJ, {"supercategory": "pitch", "image_id": "3905000001", "lines": {}},
                           json.loads(json.dumps(OBJ)) | {"image_id": "3905000005", "track_id": 2}], "categories": []}
    p = tmp_path / "x.json"; p.write_text(json.dumps(doc))
    objs = list(iter_gsr(p)); assert [o.frame for o in objs] == [1, 5]
    assert len(list(iter_gsr(p, (2, 10)))) == 1
    a = gsr_to_arrays(p, tmp_path / "c.npz"); assert a["role"].tolist() == [1, 1] and a["jersey"].tolist() == [12, 12]
    assert gsr_to_arrays(p, tmp_path / "c.npz")["frame"].tolist() == [1, 5]  # cache path


def test_declared_dims_correction_and_origin_conversion():
    px = pitch_lines_to_pixels(np.array([[1.025, 0.5]]))  # eight 4096-wide matches exceed 1.0 when normalised by 3840
    assert np.allclose(px, [[3936.0, 752.0]])
    assert np.allclose(centre_to_topleft([[0, 0], [-52.5, -34]]), [[52.5, 34], [0, 0]])


def test_load_mot(tmp_path):
    p = tmp_path / "m.txt"; p.write_text("0,1,10,20,30,40,-1,-1,-1,-1\n0,2,1,2,3,4,-1,-1,-1,-1\n1,1,11,21,30,40,-1,-1,-1,-1\n")
    m = load_mot(p); assert m[0].shape == (2, 5) and m[1][0, 1] == 11

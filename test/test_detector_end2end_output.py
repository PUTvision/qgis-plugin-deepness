from types import SimpleNamespace

import numpy as np
import pytest

from deepness.common.processing_parameters.detection_parameters import DetectorType
from deepness.processing.models.detector import Detector


def _create_detector(model_type, output_shapes, input_shape=(1, 3, 64, 64), confidence=0.5):
    # Detector without loading an ONNX file, only the attributes used by the postprocessing
    detector = Detector.__new__(Detector)
    detector.outputs_layers = [SimpleNamespace(shape=list(shape)) for shape in output_shapes]
    detector.input_shape = list(input_shape)
    detector.get_outputs_channel_names = lambda: [['a', 'b', 'c']]
    detector.model_type = model_type
    detector.confidence = confidence
    detector.iou_threshold = 0.5
    return detector


@pytest.mark.parametrize('model_type, output_shapes, expected', [
    # YOLO26 default export (end-to-end, NMS-free)
    (DetectorType.YOLO_ULTRALYTICS, [(1, 300, 6)], True),
    (DetectorType.YOLO_ULTRALYTICS_SEGMENTATION, [(1, 300, 38), (1, 32, 160, 160)], True),
    (DetectorType.YOLO_ULTRALYTICS_OBB, [(1, 300, 7)], True),
    # classic Ultralytics layout (YOLOv8, YOLO11, YOLO26 exported with NMS outside the model)
    (DetectorType.YOLO_ULTRALYTICS, [(1, 84, 8400)], False),
    (DetectorType.YOLO_ULTRALYTICS, [(1, 84, 'anchors')], False),
    (DetectorType.YOLO_ULTRALYTICS_SEGMENTATION, [(1, 116, 8400), (1, 32, 160, 160)], False),
    (DetectorType.YOLO_ULTRALYTICS_OBB, [(1, 20, 21504)], False),
    # other model types are never treated as end-to-end
    (DetectorType.YOLO_v5_v7_DEFAULT, [(1, 300, 6)], False),
])
def test_has_end2end_output(model_type, output_shapes, expected):
    detector = _create_detector(model_type, output_shapes)
    assert detector.has_end2end_output() == expected


def test_postprocessing_end2end_detection():
    detector = _create_detector(DetectorType.YOLO_ULTRALYTICS, [(1, 4, 6)])
    output = np.array([[
        [10.0, 12.0, 30.0, 40.0, 0.9, 2.0],
        [5.0, 6.0, 20.0, 25.0, 0.7, 0.0],
        [1.0, 1.0, 2.0, 2.0, 0.1, 1.0],  # below the confidence threshold
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # padding row
    ]], dtype=np.float32)

    detections = detector.postprocessing([output])

    assert len(detections) == 1
    assert [(d.bbox.x_min, d.bbox.y_min, d.bbox.x_max, d.bbox.y_max) for d in detections[0]] == [
        (10, 12, 30, 40),
        (5, 6, 20, 25),
    ]
    assert [d.clss for d in detections[0]] == [2, 0]
    np.testing.assert_allclose([d.conf for d in detections[0]], [0.9, 0.7], rtol=1e-6)


@pytest.mark.parametrize('model_type, output_shapes', [
    (DetectorType.YOLO_ULTRALYTICS, [(1, 2, 6)]),
    (DetectorType.YOLO_ULTRALYTICS_SEGMENTATION, [(1, 2, 10), (1, 4, 16, 16)]),
    (DetectorType.YOLO_ULTRALYTICS_OBB, [(1, 2, 7)]),
])
def test_postprocessing_end2end_nothing_above_threshold(model_type, output_shapes):
    detector = _create_detector(model_type, output_shapes)
    row_width = output_shapes[0][-1]
    output = np.zeros((1, 2, row_width), dtype=np.float32)
    output[0, 0, :6] = [10.0, 12.0, 30.0, 40.0, 0.2, 1.0]
    model_output = [output] + [np.zeros(shape, dtype=np.float32) for shape in output_shapes[1:]]

    assert detector.postprocessing(model_output) == [[]]


def test_postprocessing_end2end_obb():
    detector = _create_detector(DetectorType.YOLO_ULTRALYTICS_OBB, [(1, 2, 7)])
    output = np.array([[
        [32.0, 32.0, 10.0, 20.0, 0.8, 1.0, 0.1],  # x, y, w, h, score, class, angle
        [0.0] * 7,
    ]], dtype=np.float32)

    detections = detector.postprocessing([output])

    assert len(detections[0]) == 1
    det = detections[0][0]
    # w < h, so the box is stored with the longer side as width and the angle shifted by pi/2
    assert (det.bbox.x_min, det.bbox.y_min, det.bbox.x_max, det.bbox.y_max) == (22, 27, 42, 37)
    assert det.clss == 1
    assert det.bbox.rot == pytest.approx(0.1 + np.pi / 2)


def test_postprocessing_end2end_segmentation():
    detector = _create_detector(
        DetectorType.YOLO_ULTRALYTICS_SEGMENTATION, [(1, 2, 6 + 4), (1, 4, 16, 16)])
    coefficients = [1.0, 0.0, 0.0, 0.0]
    output = np.array([[
        [8.0, 8.0, 40.0, 40.0, 0.9, 1.0, *coefficients],
        [0.0] * 10,
    ]], dtype=np.float32)
    protos = np.full((1, 4, 16, 16), -10.0, dtype=np.float32)
    protos[0, 0] = 10.0  # the first prototype is 'on' everywhere

    detections = detector.postprocessing([output, protos])

    assert len(detections[0]) == 1
    det = detections[0][0]
    assert det.clss == 1
    assert det.mask.shape == (64, 64)
    # mask is cropped to the bounding box
    assert det.mask[20, 20] == 1
    assert det.mask[2, 2] == 0
    assert det.mask[50, 50] == 0


def test_number_of_output_channels_end2end_needs_class_names():
    detector = _create_detector(DetectorType.YOLO_ULTRALYTICS, [(1, 300, 6)])
    assert detector.get_number_of_output_channels() == [3]

    detector.get_outputs_channel_names = lambda: None
    with pytest.raises(Exception, match='class names'):
        detector.get_number_of_output_channels()

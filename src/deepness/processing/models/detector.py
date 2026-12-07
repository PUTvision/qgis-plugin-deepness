""" Module including the class for the object detection task and related functions
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple
from qgis.core import Qgis, QgsGeometry, QgsRectangle, QgsPointXY

import cv2
import numpy as np

from deepness.common.processing_parameters.detection_parameters import DetectorType
from deepness.processing.models.model_base import ModelBase
from deepness.processing.processing_utils import BoundingBox


@dataclass
class Detection:
    """Class that represents single detection result in object detection model

    Parameters
    ----------
    bbox : BoundingBox
        bounding box describing the detection rectangle
    conf : float
        confidence of the detection
    clss : int
        class of the detected object
    """

    bbox: BoundingBox
    """BoundingBox: bounding box describing the detection rectangle"""
    conf: float
    """float: confidence of the detection"""
    clss: int
    """int: class of the detected object"""
    mask: Optional[np.ndarray] = None
    """np.ndarray: mask of the detected object"""
    mask_offsets: Optional[Tuple[int, int]] = None
    """Tuple[int, int]: offsets of the mask"""

    def convert_to_global(self, offset_x: int, offset_y: int):
        """Apply (x,y) offset to bounding box coordinates

        Parameters
        ----------
        offset_x : int
            _description_
        offset_y : int
            _description_
        """
        self.bbox.apply_offset(offset_x=offset_x, offset_y=offset_y)

        if self.mask is not None:
            self.mask_offsets = (offset_x, offset_y)

    def get_bbox_xyxy(self) -> np.ndarray:
        """Convert stored bounding box into x1y1x2y2 format

        Returns
        -------
        np.ndarray
            Array in (x1, y1, x2, y2) format
        """
        return self.bbox.get_xyxy()
    
    def get_bbox_xyxy_rot(self) -> np.ndarray:
        """Convert stored bounding box into x1y1x2y2r format

        Returns
        -------
        np.ndarray
            Array in (x1, y1, x2, y2, r) format
        """
        return self.bbox.get_xyxy_rot()

    def get_bbox_center(self) -> Tuple[int, int]:
        """Get center of the bounding box

        Returns
        -------
        Tuple[int, int]
            Center of the bounding box
        """
        return self.bbox.get_center()

    def __lt__(self, other):
        return self.bbox.get_area() < other.bbox.get_area()


class Detector(ModelBase):
    """Class implements object detection features

    Detector model is used for detection of objects in images. It is based on YOLOv5/YOLOv7 models style.
    """

    def __init__(self, model_file_path: str):
        """Initialize object detection model

        Parameters
        ----------
        model_file_path : str
            Path to model file"""
        super(Detector, self).__init__(model_file_path)

        self.confidence = None
        """float: Confidence threshold"""
        self.iou_threshold = None
        """float: IoU threshold"""
        self.model_type: Optional[DetectorType] = None
        """DetectorType: Model type"""

    def set_inference_params(self, confidence: float, iou_threshold: float):
        """Set inference parameters

        Parameters
        ----------
        confidence : float
            Confidence threshold
        iou_threshold : float
            IoU threshold
        """
        self.confidence = confidence
        self.iou_threshold = iou_threshold

    def set_model_type_param(self, model_type: DetectorType):
        """Set model type parameters

        Parameters
        ----------
        model_type : str
            Model type
        """
        self.model_type = model_type

    @classmethod
    def get_class_display_name(cls):
        """Get class display name

        Returns
        -------
        str
            Class display name"""
        return cls.__name__

    def get_number_of_output_channels(self):
        """Get number of output channels

        Returns
        -------
        int
            Number of output channels
        """
        all_channel_names = self.get_outputs_channel_names()
        class_names = all_channel_names[0] if all_channel_names else None
        if class_names is not None:
            return [len(class_names)]  # If class names are specified, we expect to have exactly this number of channels as specidied

        if self.has_end2end_output():
            raise Exception(
                "End-to-end (NMS-free) YOLO output does not encode the number of classes. "
                "Add class names to the model metadata (Ultralytics export does it by default)."
            )

        model_type_params = self.model_type.get_parameters()

        shape_index = -2 if model_type_params.has_inverted_output_shape else -1

        if len(self.outputs_layers) == 1:
            # YOLO_ULTRALYTICS_OBB
            if self.model_type == DetectorType.YOLO_ULTRALYTICS_OBB:
                return [self.outputs_layers[0].shape[shape_index] - 4 - 1]
            
            elif model_type_params.skipped_objectness_probability:
                return [self.outputs_layers[0].shape[shape_index] - 4]
            
            return [self.outputs_layers[0].shape[shape_index] - 4 - 1]  # shape - 4 bboxes - 1 conf
        
        # YOLO_ULTRALYTICS_SEGMENTATION
        elif len(self.outputs_layers) == 2 and self.model_type == DetectorType.YOLO_ULTRALYTICS_SEGMENTATION:
            return [self.outputs_layers[0].shape[shape_index] - 4 - self.outputs_layers[1].shape[1]]
        
        else:
            raise NotImplementedError("Model with multiple output layer is not supported! Use only one output layer.")

    def postprocessing(self, model_output):
        """Postprocess model output

            NOTE: Maybe refactor this, as it has many added layers of checks which can be simplified.

        Parameters
        ----------
        model_output : list
            Model output

        Returns
        -------
        list
            Batch of lists of detections
        """
        if self.confidence is None or self.iou_threshold is None:
            return Exception(
                "Confidence or IOU threshold is not set for model. Use self.set_inference_params"
            )

        if self.model_type is None:
            return Exception(
                "Model type is not set for model. Use self.set_model_type_param"
            )

        batch_detection = []
        outputs_range = len(model_output)
        
        if self.model_type == DetectorType.YOLO_ULTRALYTICS_SEGMENTATION or self.model_type == DetectorType.YOLO_v9:
            outputs_range = len(model_output[0])

        for i in range(outputs_range):
            masks = None
            rots = None
            detections = []

            if self.model_type == DetectorType.YOLO_v5_v7_DEFAULT:
                boxes, conf, classes = self._postprocessing_YOLO_v5_v7_DEFAULT(model_output[0][i])
            elif self.model_type == DetectorType.YOLO_v6:
                boxes, conf, classes = self._postprocessing_YOLO_v6(model_output[0][i])
            elif self.model_type == DetectorType.YOLO_v9:
                boxes, conf, classes = self._postprocessing_YOLO_v9(model_output[0][i])
            elif self.has_end2end_output():
                protos = model_output[1][i] if len(model_output) > 1 else None
                boxes, conf, classes, masks, rots = self._postprocessing_YOLO_ULTRALYTICS_END2END(model_output[0][i], protos)
            elif self.model_type == DetectorType.YOLO_ULTRALYTICS:
                boxes, conf, classes = self._postprocessing_YOLO_ULTRALYTICS(model_output[0][i])
            elif self.model_type == DetectorType.YOLO_ULTRALYTICS_SEGMENTATION:
                boxes, conf, classes, masks = self._postprocessing_YOLO_ULTRALYTICS_SEGMENTATION(model_output[0][i], model_output[1][i])
            elif self.model_type == DetectorType.YOLO_ULTRALYTICS_OBB:
                boxes, conf, classes, rots = self._postprocessing_YOLO_ULTRALYTICS_OBB(model_output[0][i])
            else:
                raise NotImplementedError(f"Model type not implemented! ('{self.model_type}')")

            masks = masks if masks is not None else [None] * len(boxes)
            rots = rots if rots is not None else [0.0] * len(boxes)

            for b, c, cl, m, r in zip(boxes, conf, classes, masks, rots):
                det = Detection(
                    bbox=BoundingBox(
                        x_min=b[0],
                        x_max=b[2],
                        y_min=b[1],
                        y_max=b[3],
                        rot=r),
                    conf=c,
                    clss=cl,
                    mask=m,
                )
                detections.append(det)

            batch_detection.append(detections)

        return batch_detection

    def _postprocessing_YOLO_v5_v7_DEFAULT(self, model_output):
        outputs_filtered = np.array(
            list(filter(lambda x: x[4] >= self.confidence, model_output))
        )

        if len(outputs_filtered.shape) < 2:
            return [], [], []

        probabilities = outputs_filtered[:, 4]

        outputs_x1y1x2y2 = self.xywh2xyxy(outputs_filtered)

        pick_indxs = self.non_max_suppression_fast(
            outputs_x1y1x2y2,
            probs=probabilities,
            iou_threshold=self.iou_threshold)

        outputs_nms = outputs_x1y1x2y2[pick_indxs]

        boxes = np.array(outputs_nms[:, :4], dtype=int)
        conf = outputs_nms[:, 4]
        classes = np.argmax(outputs_nms[:, 5:], axis=1)

        return boxes, conf, classes

    def _postprocessing_YOLO_v6(self, model_output):
        outputs_filtered = np.array(
            list(filter(lambda x: np.max(x[5:]) >= self.confidence, model_output))
        )

        if len(outputs_filtered.shape) < 2:
            return [], [], []

        probabilities = outputs_filtered[:, 4]

        outputs_x1y1x2y2 = self.xywh2xyxy(outputs_filtered)

        pick_indxs = self.non_max_suppression_fast(
            outputs_x1y1x2y2,
            probs=probabilities,
            iou_threshold=self.iou_threshold)

        outputs_nms = outputs_x1y1x2y2[pick_indxs]

        boxes = np.array(outputs_nms[:, :4], dtype=int)
        conf = np.max(outputs_nms[:, 5:], axis=1)
        classes = np.argmax(outputs_nms[:, 5:], axis=1)

        return boxes, conf, classes

    def _postprocessing_YOLO_v9(self, model_output):
        model_output = np.transpose(model_output, (1, 0))

        outputs_filtered = np.array(
            list(filter(lambda x: np.max(x[4:]) >= self.confidence, model_output))
        )

        if len(outputs_filtered.shape) < 2:
            return [], [], []

        probabilities = np.max(outputs_filtered[:, 4:], axis=1)

        outputs_x1y1x2y2 = self.xywh2xyxy(outputs_filtered)

        pick_indxs = self.non_max_suppression_fast(
            outputs_x1y1x2y2,
            probs=probabilities,
            iou_threshold=self.iou_threshold)

        outputs_nms = outputs_x1y1x2y2[pick_indxs]

        boxes = np.array(outputs_nms[:, :4], dtype=int)
        conf = np.max(outputs_nms[:, 4:], axis=1)
        classes = np.argmax(outputs_nms[:, 4:], axis=1)

        return boxes, conf, classes

    def _postprocessing_YOLO_ULTRALYTICS(self, model_output):
        model_output = np.transpose(model_output, (1, 0))

        outputs_filtered = np.array(
            list(filter(lambda x: np.max(x[4:]) >= self.confidence, model_output))
        )

        if len(outputs_filtered.shape) < 2:
            return [], [], []

        probabilities = np.max(outputs_filtered[:, 4:], axis=1)

        outputs_x1y1x2y2 = self.xywh2xyxy(outputs_filtered)

        pick_indxs = self.non_max_suppression_fast(
            outputs_x1y1x2y2,
            probs=probabilities,
            iou_threshold=self.iou_threshold)

        outputs_nms = outputs_x1y1x2y2[pick_indxs]

        boxes = np.array(outputs_nms[:, :4], dtype=int)
        conf = np.max(outputs_nms[:, 4:], axis=1)
        classes = np.argmax(outputs_nms[:, 4:], axis=1)

        return boxes, conf, classes

    def _postprocessing_YOLO_ULTRALYTICS_SEGMENTATION(self, detections, protos):        
        detections = np.transpose(detections, (1, 0))
        
        number_of_class = self.get_number_of_output_channels()[0]
        mask_start_index = 4 + number_of_class
        
        outputs_filtered = np.array(
            list(filter(lambda x: np.max(x[4:4+number_of_class]) >= self.confidence, detections))
        )

        if len(outputs_filtered.shape) < 2:
            return [], [], [], []
        
        probabilities = np.max(outputs_filtered[:, 4:4+number_of_class], axis=1)

        outputs_x1y1x2y2 = self.xywh2xyxy(outputs_filtered)

        pick_indxs = self.non_max_suppression_fast(
            outputs_x1y1x2y2,
            probs=probabilities,
            iou_threshold=self.iou_threshold)

        outputs_nms = outputs_x1y1x2y2[pick_indxs]

        boxes = np.array(outputs_nms[:, :4], dtype=int)
        conf = np.max(outputs_nms[:, 4:4+number_of_class], axis=1)
        classes = np.argmax(outputs_nms[:, 4:4+number_of_class], axis=1)
        masks_in = np.array(outputs_nms[:, mask_start_index:], dtype=float)
        
        masks = self.process_mask(protos, masks_in, boxes)

        return boxes, conf, classes, masks
    
    def _postprocessing_YOLO_ULTRALYTICS_OBB(self, model_output):
        model_output = np.transpose(model_output, (1, 0))

        outputs_filtered = np.array(
            list(filter(lambda x: np.max(x[4:-1]) >= self.confidence, model_output))
        )

        if len(outputs_filtered.shape) < 2:
            return [], [], [], []

        probabilities = np.max(outputs_filtered[:, 4:-1], axis=1)
        rotations = outputs_filtered[:, -1]

        outputs_x1y1x2y2_rot = self.xywhr2xyxyr(outputs_filtered, rotations)

        pick_indxs = self.non_max_suppression_fast(
            outputs_x1y1x2y2_rot,
            probs=probabilities,
            iou_threshold=self.iou_threshold,
            with_rot=True)
        
        outputs_nms = outputs_x1y1x2y2_rot[pick_indxs]

        boxes = np.array(outputs_nms[:, :4], dtype=int)
        conf = np.max(outputs_nms[:, 4:-1], axis=1)
        classes = np.argmax(outputs_nms[:, 4:-1], axis=1)
        rots = outputs_nms[:, -1]

        return boxes, conf, classes, rots

    def has_end2end_output(self) -> bool:
        """Check if the model has the end-to-end (NMS-free) Ultralytics output, e.g. YOLO26 exported with its NMS-free head.

        Such models output (batch, max_det, 6 + extra) with rows [x1, y1, x2, y2, score, class_id, extra...]
        (for OBB: [x, y, w, h, score, class_id, angle]), instead of (batch, 4 + classes + extra, anchors).
        The number of anchors is never as small as the row width, so the last dimension tells the layouts apart.

        Returns
        -------
        bool
            True if the output is in the end-to-end format
        """
        if self.model_type not in (
            DetectorType.YOLO_ULTRALYTICS,
            DetectorType.YOLO_ULTRALYTICS_SEGMENTATION,
            DetectorType.YOLO_ULTRALYTICS_OBB,
        ):
            return False

        row_width = self.outputs_layers[0].shape[-1]
        if not isinstance(row_width, int):
            return False  # dynamic number of anchors in the classic layout

        if self.model_type == DetectorType.YOLO_ULTRALYTICS_OBB:
            return row_width == 7
        if self.model_type == DetectorType.YOLO_ULTRALYTICS_SEGMENTATION:
            if len(self.outputs_layers) != 2:
                return False
            return row_width == 6 + self.outputs_layers[1].shape[1]
        return row_width == 6

    def _postprocessing_YOLO_ULTRALYTICS_END2END(self, detections, protos=None):
        """Postprocess the end-to-end (NMS-free) Ultralytics output of one image.

        Rows are already one per object (no NMS needed), sorted by score:
        detection and segmentation: [x1, y1, x2, y2, score, class_id, mask coefficients...],
        OBB: [x, y, w, h, score, class_id, angle].
        """
        outputs_filtered = detections[detections[:, 4] >= self.confidence]
        masks = None
        rots = None

        if self.model_type == DetectorType.YOLO_ULTRALYTICS_OBB:
            outputs_filtered = self.xywhr2xyxyr(outputs_filtered, outputs_filtered[:, -1])
            rots = outputs_filtered[:, -1]

        boxes = np.array(outputs_filtered[:, :4], dtype=int)
        conf = outputs_filtered[:, 4]
        classes = np.array(outputs_filtered[:, 5], dtype=int)

        if self.model_type == DetectorType.YOLO_ULTRALYTICS_SEGMENTATION and len(outputs_filtered) > 0:
            masks_in = np.array(outputs_filtered[:, 6:], dtype=float)
            masks = self.process_mask(protos, masks_in, boxes)

        return boxes, conf, classes, masks, rots

    # based on https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/ops.py#L638C1-L638C67
    def process_mask(self, protos, masks_in, bboxes):
        c, mh, mw = protos.shape  # CHW
        ih, iw = self.input_shape[2:]

        masks = self.sigmoid(np.matmul(masks_in, protos.astype(float).reshape(c, -1))).reshape(-1, mh, mw)

        downsampled_bboxes = bboxes.copy().astype(float)
        downsampled_bboxes[:, 0] *= mw / iw
        downsampled_bboxes[:, 2] *= mw / iw
        downsampled_bboxes[:, 3] *= mh / ih
        downsampled_bboxes[:, 1] *= mh / ih

        masks = self.crop_mask(masks, downsampled_bboxes)
        scaled_masks = np.zeros((len(masks), ih, iw))

        for i in range(len(masks)):
            scaled_masks[i] = cv2.resize(masks[i], (iw, ih), interpolation=cv2.INTER_LINEAR)

        masks = np.uint8(scaled_masks >= 0.5)
            
        return masks

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    @staticmethod
    # based on https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/ops.py#L598C1-L614C65
    def crop_mask(masks, boxes):
        n, h, w = masks.shape
        x1, y1, x2, y2 = np.split(boxes[:, :, None], 4, axis=1)  # x1 shape(n,1,1)
        r = np.arange(w, dtype=x1.dtype)[None, None, :]  # rows shape(1,1,w)
        c = np.arange(h, dtype=x1.dtype)[None, :, None]  # cols shape(1,h,1)

        return masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))

    @staticmethod
    def xywh2xyxy(x: np.ndarray) -> np.ndarray:
        """Convert bounding box from (x,y,w,h) to (x1,y1,x2,y2) format

        Parameters
        ----------
        x : np.ndarray
            Bounding box in (x,y,w,h) format with classes' probabilities

        Returns
        -------
        np.ndarray
            Bounding box in (x1,y1,x2,y2) format
        """
        y = np.copy(x)
        y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
        y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
        y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
        y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
        return y

    @staticmethod
    def xywhr2xyxyr(bbox: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """Convert bounding box from (x,y,w,h,r) to (x1,y1,x2,y2,r) format, keeping rotated boxes in range [0, pi/2]

        Parameters
        ----------
        bbox : np.ndarray
            Bounding box in (x,y,w,h) format with classes' probabilities and rotations

        Returns
        -------
        np.ndarray
            Bounding box in (x1,y1,x2,y2,r) format, keep classes' probabilities
        """
        x, y, w, h = bbox[:, 0], bbox[:, 1], bbox[:, 2], bbox[:, 3]

        w_ = np.where(w > h, w, h)
        h_ = np.where(w > h, h, w)
        r_ = np.where(w > h, rot, rot + np.pi / 2) % np.pi

        new_bbox_xywh = np.stack([x, y, w_, h_], axis=1)
        new_bbox_xyxy = Detector.xywh2xyxy(new_bbox_xywh)

        return np.concatenate([new_bbox_xyxy, bbox[:, 4:-1], r_[:, None]], axis=1)


    @staticmethod
    def non_max_suppression_fast(boxes: np.ndarray, probs: np.ndarray, iou_threshold: float, with_rot: bool = False) -> List:
        """Apply non-maximum suppression to bounding boxes

        Based on:
        https://github.com/amusi/Non-Maximum-Suppression/blob/master/nms.py

        Parameters
        ----------
        boxes : np.ndarray
            Bounding boxes in (x1,y1,x2,y2) format or (x1,y1,x2,y2,r) format if with_rot is True
        probs : np.ndarray
            Confidence scores
        iou_threshold : float
            IoU threshold
        with_rot: bool
            If True, use rotated IoU

        Returns
        -------
        List
            List of indexes of bounding boxes to keep
        """
        # If no bounding boxes, return empty list
        if len(boxes) == 0:
            return []

        # Bounding boxes
        boxes = np.array(boxes)

        # coordinates of bounding boxes
        start_x = boxes[:, 0]
        start_y = boxes[:, 1]
        end_x = boxes[:, 2]
        end_y = boxes[:, 3]

        if with_rot:
            # Rotations of bounding boxes
            rotations = boxes[:, 4]

        # Confidence scores of bounding boxes
        score = np.array(probs)

        # Picked bounding boxes
        picked_boxes = []

        # Compute areas of bounding boxes
        areas = (end_x - start_x + 1) * (end_y - start_y + 1)

        # Sort by confidence score of bounding boxes
        order = np.argsort(score, kind="stable")  # stable - deterministic order of equal scores

        # Iterate bounding boxes
        while order.size > 0:
            # The index of largest confidence score
            index = order[-1]

            # Pick the bounding box with largest confidence score
            picked_boxes.append(index)

            if not with_rot:
                ratio = Detector.compute_iou(index, order, start_x, start_y, end_x, end_y, areas)
            else:
                ratio = Detector.compute_rotated_iou(index, order, start_x, start_y, end_x, end_y, rotations, areas)

            left = np.where(ratio < iou_threshold)
            order = order[left]

        return picked_boxes

    @staticmethod
    def compute_iou(index: int, order: np.ndarray, start_x: np.ndarray, start_y: np.ndarray, end_x: np.ndarray, end_y: np.ndarray, areas: np.ndarray) -> np.ndarray:
        """Compute IoU for bounding boxes
        
        Parameters
        ----------
        index : int
            Index of the bounding box
        order : np.ndarray
            Order of bounding boxes
        start_x : np.ndarray
            Start x coordinate of bounding boxes
        start_y : np.ndarray
            Start y coordinate of bounding boxes
        end_x : np.ndarray
            End x coordinate of bounding boxes
        end_y : np.ndarray
            End y coordinate of bounding boxes
        areas : np.ndarray
            Areas of bounding boxes

        Returns
        -------
        np.ndarray
            IoU values
        """
        
        # Compute ordinates of intersection-over-union(IOU)
        x1 = np.maximum(start_x[index], start_x[order[:-1]])
        x2 = np.minimum(end_x[index], end_x[order[:-1]])
        y1 = np.maximum(start_y[index], start_y[order[:-1]])
        y2 = np.minimum(end_y[index], end_y[order[:-1]])

        # Compute areas of intersection-over-union
        w = np.maximum(0.0, x2 - x1 + 1)
        h = np.maximum(0.0, y2 - y1 + 1)
        intersection = w * h

        # Compute the ratio between intersection and union
        return intersection / (areas[index] + areas[order[:-1]] - intersection)
    

    @staticmethod
    def compute_rotated_iou(index: int, order: np.ndarray, start_x: np.ndarray, start_y: np.ndarray, end_x: np.ndarray, end_y: np.ndarray, rotations: np.ndarray, areas: np.ndarray) -> np.ndarray:
        """Compute IoU for rotated bounding boxes
        
        Parameters
        ----------
        index : int
            Index of the bounding box
        order : np.ndarray
            Order of bounding boxes
        start_x : np.ndarray
            Start x coordinate of bounding boxes
        start_y : np.ndarray
            Start y coordinate of bounding boxes
        end_x : np.ndarray
            End x coordinate of bounding boxes
        end_y : np.ndarray
            End y coordinate of bounding boxes
        rotations : np.ndarray
            Rotations of bounding boxes (in radians, around the center)
        areas : np.ndarray
            Areas of bounding boxes

        Returns
        -------
        np.ndarray
            IoU values
        """

        def create_rotated_geom(x1, y1, x2, y2, rotation):
            """Helper function to create a rotated QgsGeometry rectangle"""
            # Define the corners of the box before rotation
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            # Create a rectangle using QgsRectangle
            rect = QgsRectangle(QgsPointXY(x1, y1), QgsPointXY(x2, y2))
            
            # Convert to QgsGeometry
            geom = QgsGeometry.fromRect(rect)
            
            # Rotate the geometry around its center
            result = geom.rotate(np.degrees(rotation), QgsPointXY(center_x, center_y))

            if result == Qgis.GeometryOperationResult.Success:
                return geom
            else:
                return QgsGeometry()

        # Create the rotated geometry for the current bounding box
        geom1 = create_rotated_geom(start_x[index], start_y[index], end_x[index], end_y[index], rotations[index])
        
        iou_values = []
        
        # Iterate over the rest of the boxes in order and calculate IoU
        for i in range(len(order) - 1):
            # Create the rotated geometry for the other boxes in the order
            geom2 = create_rotated_geom(start_x[order[i]], start_y[order[i]], end_x[order[i]], end_y[order[i]], rotations[order[i]])
            
            # Compute the intersection geometry
            intersection_geom = geom1.intersection(geom2)

            # Check if intersection is empty
            if intersection_geom.isEmpty():
                intersection_area = 0.0
            else:
                # Compute the intersection area
                intersection_area = intersection_geom.area()
            
            # Compute the union area
            union_area = areas[index] + areas[order[i]] - intersection_area
            
            # Compute IoU
            iou = intersection_area / union_area if union_area > 0 else 0.0
            iou_values.append(iou)
        
        return np.array(iou_values)


    def check_loaded_model_outputs(self):
        """Check if model outputs are valid.
        Valid model are:
            - has 1 or 2 outputs layer
            - output layer shape length is 3
            - batch size is 1
        """

        if len(self.outputs_layers) == 1 or len(self.outputs_layers) == 2:
            shape = self.outputs_layers[0].shape

            if len(shape) != 3:
                raise Exception(
                    f"Detection model output should have 3 dimensions: (Batch_size, detections, values). "
                    f"Actually has: {shape}"
                )

        else:
            raise NotImplementedError("Model with multiple output layer is not supported! Use only one output layer.")

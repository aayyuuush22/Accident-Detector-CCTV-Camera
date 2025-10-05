import numpy as np
from collections import defaultdict
import time

class SimpleTracker:
    """
    A very simple, naive object tracker based on proximity matching.
    This is not used in the main detector.py but is provided for completeness.
    """
    def __init__(self):
        # A counter for assigning new unique IDs to objects
        self.next_id = 0
        # Stores active objects: id -> (center_x, center_y, last_seen_timestamp)
        self.objects = {}  
        # Stores historical positions for plotting or analysis: id -> list of (cx, cy, t)
        self.history = defaultdict(list) 

    def update(self, detections):
        """
        Updates the tracker state based on new detections.

        Args:
            detections (list): A list of tuples, e.g., (x1, y1, x2, y2, cls) for bounding box coordinates and class.

        Returns:
            dict: The updated list of tracked objects (id -> (cx, cy, now)).
        """
        now = time.time()
        new_objects = {}
        
        # Calculate centers of new detections
        centers = [( (x1+x2)/2, (y1+y2)/2 ) for (x1,y1,x2,y2,cls) in detections]
        
        # Naive matching: match by nearest center within a threshold
        MATCH_THRESHOLD = 80 # Maximum pixel distance to consider a match
        
        for c in centers:
            matched = None
            
            # Check existing objects for proximity
            for oid,(ocx,ocy,ot) in self.objects.items():
                distance = ( (ocx-c[0])**2 + (ocy-c[1])**2 )**0.5
                if distance < MATCH_THRESHOLD:
                    matched = oid
                    break
            
            if matched is None:
                # No match found, assign a new ID
                oid = self.next_id
                self.next_id += 1
            else:
                # Match found, reuse existing ID
                oid = matched
            
            # Update object status
            new_objects[oid] = (c[0], c[1], now)
            self.history[oid].append((c[0], c[1], now))
        
        # Replace old list of objects with new list
        self.objects = new_objects
        return self.objects
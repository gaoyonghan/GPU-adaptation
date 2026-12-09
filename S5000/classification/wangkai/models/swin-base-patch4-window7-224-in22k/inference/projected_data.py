from imagenet_eval import ImageNetValidation as OriginalImageNetValidation

class ImageNetValidation(OriginalImageNetValidation):
    def __init__(self,image_dir,processor,limit):
        super().__init__(image_dir,processor,None)
        self.original_manifest_count=self.manifest_count
        self.excluded_class_id=850
        self.excluded_images=sum(target==850 for _,target in self.samples)
        if self.excluded_images!=50: raise ValueError("Expected 50 ambiguous teddy bear images")
        self.samples=[(name,target if target<850 else target-1) for name,target in self.samples if target!=850]
        self.synsets=[name for i,name in enumerate(self.synsets) if i!=850]
        if len(self.samples)!=49950 or len(self.synsets)!=999:
            raise ValueError("Unexpected validated evaluation scope")
        if limit is not None:
            if limit>len(self.samples): raise ValueError("--limit exceeds available evaluation images")
            self.samples=self.samples[:limit]

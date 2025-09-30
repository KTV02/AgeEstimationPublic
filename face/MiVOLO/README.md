Age Estimation based on face and Body images

- as part of the Age Estimation pipline including gait and voice

! This readme explains using the model without the Docker !

Features

- Age Estimation based on face and Body or Body alone
- Expainability with LIME 
- Programatic and CLI interface
- Adjusted Pickling to be able to run on windows and linux

Installation:
- Install requirements txt like: conda create --name <env> --file requirements.txt
 -> torch and torchvision must match the installed cuda version, please check the documentation
 -> you can use testForCuda.py for testing
 -> To come: deploy via docker

Usage:

- CLI:

	python multiInferenceNew.py ^
	--input "images/14_1_1_20170116235127595.jpg" ^   (optional, program promts you for input otherwise)
	--output "output" ^
	--detector-weights "models/yolov8x_person_face.pt" ^
	--checkpoint "models/mivolo_imbd.pth.tar" ^
	--device "cuda:0" ^
	--with-persons ^	(optional, only face is used otherwise)	
	--draw		(optional if you want graphical output)

- Programatic:
	
	- Use like example in inferenceTest.py
	-> create Inference session (loads model) and run inference on it

Important Classes:

multiInferenceNew.py -> Main Controller for Session and Inference
predictor.py -> Intermediate step for prediction, handles face and body detection using Yolo detector
mi_volo.py -> controls operation of model and LIME

Acknowledgements:

Original Github of Study: MiVOLO: Multi-input Transformer for Age and Gender Estimation
- https://github.com/WildChlamydia/MiVOLO/tree/main
"""model_resnet50.py
Transfer Learning pipeline using ResNet50 for Klasifikasi Daun Herbal.
This script assumes the dataset directory has subfolders per class and uses
ImageDataGenerator for training/validation.
Usage:
    python model_resnet50.py --data_dir path/to/dataset --epochs 10 --batch_size 16
Outputs:
    - saved model: resnet50_finetuned.h5
    - training history: history_resnet50.json
"""

import argparse
import json
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

def build_model(num_classes, input_shape=(224,224,3), dropout_rate=0.4):
    base = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(dropout_rate)(x)
    x = Dense(256, activation='relu')(x)
    out = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base.input, outputs=out)

    # Freeze base layers initially
    for layer in base.layers:
        layer.trainable = False

    return model

def main(args):
    data_dir = args.data_dir
    img_size = (224,224)
    batch_size = args.batch_size
    epochs = args.epochs
    lr = args.lr

    # Data generators
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        subset='training',
        class_mode='categorical'
    )

    val_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        subset='validation',
        class_mode='categorical'
    )

    num_classes = len(train_gen.class_indices)
    model = build_model(num_classes, input_shape=(img_size[0], img_size[1], 3))
    model.compile(optimizer=Adam(learning_rate=lr), loss='categorical_crossentropy', metrics=['accuracy'])

    # Callbacks
    os.makedirs('checkpoints', exist_ok=True)
    chk = ModelCheckpoint('checkpoints/resnet50_best.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
    es = EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True, verbose=1)
    rl = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=[chk, es, rl]
    )

    # Optionally unfreeze some layers and fine-tune
    # Unfreeze last block of ResNet50
    for layer in model.layers[-50:]:
        if not isinstance(layer, Dense):
            layer.trainable = True

    model.compile(optimizer=Adam(learning_rate=lr/10), loss='categorical_crossentropy', metrics=['accuracy'])
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=max(3, epochs//3),
        callbacks=[chk, es, rl]
    )

    # Save final model and history
    model.save('resnet50_finetuned.h5')

    hist = {}
    for k in history.history:
        hist[k] = history.history[k]
    for k in history2.history:
        hist.setdefault(k, []).extend(history2.history[k])

    with open('history_resnet50.json', 'w') as f:
        json.dump(hist, f, indent=2)

    print('Training finished. Model saved to resnet50_finetuned.h5 and history_resnet50.json')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help='Path to dataset directory with class subfolders')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    main(args)

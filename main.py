import kagglehub

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, accuracy_score

from keras.utils import image_dataset_from_directory
from keras.models import Sequential
from keras import layers

from keras.callbacks import EarlyStopping
from keras.losses import SparseCategoricalCrossentropy

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from keras.applications import MobileNetV2


path = "./train"
img_size = (48, 48)
batch_size = 64

data_augmentation = Sequential(
  [
      layers.Input((img_size[0], img_size[1], 1)),
      layers.Rescaling(1./255),
      layers.RandomFlip("horizontal"),
      layers.RandomRotation(0.1),
      layers.RandomZoom(0.1),
  ]
)


def cnn_model(num_classes):
    model = Sequential([
        data_augmentation,
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Dropout(0.2),
        layers.Flatten(),

        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile('adam',
                loss=SparseCategoricalCrossentropy(),
                metrics=['accuracy'])

    return model



Xtrain, Xval = image_dataset_from_directory(path,
                                      subset='both',
                                      validation_split=0.2,
                                      image_size=img_size,
                                      batch_size=batch_size,
                                      shuffle=True,
                                      seed=123,
                                      color_mode='grayscale')

classes = Xtrain.class_names

brojac={}
for img, label in Xtrain:
    for l in label.numpy():
        ime_klase = classes[int(l)]
        brojac[ime_klase] = brojac.get(ime_klase,0)+1
for i in classes:
    print(brojac[i])

#Balansiranje podataka
#Undersampling klase 'happy' na 3500 slika
target_class = classes.index("happy")
target_size = 3500

data = Xtrain.unbatch()
happy_data = data.filter(lambda x, y: tf.equal(y, target_class))
happy_data = happy_data.shuffle(7000).take(target_size)
other_data = data.filter(lambda x, y: tf.not_equal(y, target_class))
data = other_data.concatenate(happy_data)

#Oversampling klase 'disgust' na 3500 slika
target_class = classes.index("disgust")
target_size = 3500

disgust_data = data.filter(lambda x, y: tf.equal(y, target_class))
count = disgust_data.reduce(0, lambda x, _: x + 1).numpy()
repeat_factor = int(np.ceil(target_size / count))
disgust_oversampled = disgust_data.repeat(repeat_factor).take(target_size)
other_data = data.filter(lambda x, y: tf.not_equal(y, target_class))
Xtrain = other_data.concatenate(disgust_oversampled)
Xtrain = Xtrain.shuffle(10000,reshuffle_each_iteration=True).batch(batch_size)


#Prikaz po jednog primerka iz svake klase
pronadjene = {}
for slike, labele in Xtrain.unbatch():
    klasa = classes[labele.numpy()]

    if klasa not in pronadjene:
        pronadjene[klasa] = slike

    if len(pronadjene) == 7:
        break

plt.figure(figsize=(15, 5))
for i, (naziv, slika) in enumerate(pronadjene.items()):
    plt.subplot(1, 7, i + 1)
    plt.imshow(slika, cmap='gray')
    plt.title(naziv)
    plt.axis("off")
plt.show()

#Histogram raspodele odbiraka po klasama
brojac={}
for img, label in Xtrain:
    for l in label.numpy():
        ime_klase = classes[int(l)]
        brojac[ime_klase] = brojac.get(ime_klase,0)+1

plt.figure()
plt.title("Histogram raspodele odbiraka po klasama")
plt.bar(brojac.keys(),brojac.values())
plt.show()



num_classes = len(classes)
model = cnn_model(num_classes)
model.summary()

es = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1)
history = model.fit(Xtrain,
                    epochs=30,
                    validation_data=Xval,
                    callbacks=[es],
                    verbose=1)

plt.figure()
plt.subplot(121)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Accuracy')
plt.subplot(122)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Loss')
plt.show()

y_true = np.array([])
y_pred = np.array([])
for img, lab in Xval:
    y_true = np.concatenate([y_true, lab.numpy()])
    y_pred = np.concatenate([y_pred, np.argmax(model.predict(img, verbose=0), axis=1)])

print(f"Tacnost modela je: {100 * accuracy_score(y_true, y_pred):.2f}%")

print("Detaljne preformanse po emocijama:")
print(classification_report(y_true, y_pred, target_names=classes))

#Prikaz konfuzione matrice nad test skupom
cm = confusion_matrix(y_true, y_pred, normalize='true')
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes).plot()
plt.show()

y_true = np.array([])
y_pred = np.array([])
for img, lab in Xtrain:
    y_true = np.concatenate([y_true, lab.numpy()])
    y_pred = np.concatenate([y_pred, np.argmax(model.predict(img, verbose=0), axis=1)])

#Prikaz konfuzione matrice nad trening skupom
cm = confusion_matrix(y_true, y_pred, normalize='true')
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes).plot()
plt.show()

#Prikaz primera dobro i lose klasifikovanih slika
pogodjeni = {}
promaseni = {}

for slike, labele in Xval.unbatch():
    pred = np.argmax(model.predict(slike[np.newaxis, ...], verbose=0))
    prava = labele.numpy()
    ime_prave = classes[prava]

    if prava == pred and ime_prave not in pogodjeni:
        pogodjeni[ime_prave] = slike.numpy().squeeze()

    if prava != pred and ime_prave not in promaseni:
        promaseni[ime_prave] = (slike.numpy().squeeze(), classes[pred])

    if len(pogodjeni) == 7 and len(promaseni) == 7:
        break

plt.figure(figsize=(15, 10))
for i, klasa in enumerate(classes):
    plt.subplot(2, 7, i + 1)
    plt.imshow(pogodjeni[klasa], cmap='gray')
    plt.title(f"Dobra predikcija\n{klasa}", color='green')
    plt.axis('off')

    # Donji red - Promašeni
    plt.subplot(2, 7, i + 8)
    slika, misli = promaseni[klasa]
    plt.imshow(slika, cmap='gray')
    plt.title(f"Stvarna: {klasa}\nPredikcija: {misli}", color='red')
    plt.axis('off')

plt.tight_layout()
plt.show()
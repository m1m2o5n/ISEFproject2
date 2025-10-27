/* const apiKey = "5559cf41152a0a98168aaf2240a76c59"; 
    const cityInput = document.getElementById("cityInput");
    const searchBtn = document.getElementById("searchBtn");
    const weatherResult = document.getElementById("weatherResult");
    const ctx = document.getElementById('tempChart').getContext('2d');

    let tempChart; 
    let aiChart;

    weatherResult.style.display = "none";
    document.getElementById("tempChart").style.display = "none";
    document.getElementById("aiChart").style.display = "none";

    searchBtn.addEventListener("click", () => {
        const city = cityInput.value.trim();
        if(city === "") {
            alert("من فضلك ادخل اسم المدينة");
            return;
        }
        fetchWeather(city);
    });

    async function fetchWeather(city) {
        const url = `https://api.openweathermap.org/data/2.5/forecast?q=${encodeURIComponent(city)}&appid=${apiKey}&units=metric&lang=ar`;

        try {
            const response = await fetch(url);
            const data = await response.json();

            if(data.cod === "404") {
                weatherResult.innerHTML = "المدينة غير موجودة";
                weatherResult.style.display = "block";
                return;
            }

            const current = data.list[0];
            const temp = current.main.temp;
            const description = current.weather[0].description;
            const humidity = current.main.humidity;
            const wind = current.wind.speed;

            const labels = data.list.slice(0, 8).map(item => item.dt_txt.split(" ")[1].slice(0,5));
            const temps = data.list.slice(0, 8).map(item => item.main.temp);

            const predicted = await trainAndPredict(temps);

            weatherResult.style.display = "block";
            document.getElementById("tempChart").style.display = "block";
            document.getElementById("aiChart").style.display = "block";

            weatherResult.innerHTML = `
                <p>المدينة: <strong>${city}</strong></p>
                <p>درجة الحرارة الحالية: <strong>${temp}°C</strong></p>
                <p>الطقس: <strong>${description}</strong></p>
                <p>الرطوبة: <strong>${humidity}%</strong></p>
                <p>الرياح: <strong>${wind} m/s</strong></p>
            `;

            const aiBox = document.getElementById("aiPrediction");
            if (predicted !== null) {
                aiBox.innerHTML = `🌡️ درجة الحرارة المتوقعة للفترة القادمة: <strong>${predicted.toFixed(1)}°C</strong>`;
            } else {
                aiBox.innerHTML = `⚠️ لم يتمكن الذكاء الاصطناعي من التنبؤ بالحرارة`;
            }

            if (predicted !== null) renderAIChart(temps, predicted);

            const labelsWithPred = labels.slice();
            labelsWithPred.push("تنبؤ");
            const tempsWithPred = temps.slice();
            tempsWithPred.push(predicted !== null ? predicted : NaN);

            renderChart(labelsWithPred, tempsWithPred, temps.length);
        } catch (error) {
            weatherResult.innerHTML = "حدث خطأ حاول مرة أخرى";
            weatherResult.style.display = "block";
            console.error(error);
        }
    }

    async function trainAndPredict(temps) {
        try {
            if(!window.tf) return null;
            const windowSize = 4;
            if(temps.length < windowSize + 1) {
                const avg = temps.reduce((a,b)=>a+b,0)/temps.length;
                return avg;
            }
            const xs = [], ys = [];
            for(let i = 0; i <= temps.length - (windowSize + 1); i++) {
                const window = temps.slice(i, i + windowSize);
                const target = temps[i + windowSize];
                xs.push(window);
                ys.push(target);
            }
            const allValues = temps.slice();
            const min = Math.min(...allValues);
            const max = Math.max(...allValues);
            const range = max - min || 1;
            const xsNorm = xs.map(arr => arr.map(v => (v - min) / range));
            const ysNorm = ys.map(v => (v - min) / range);
            const model = tf.sequential();
            model.add(tf.layers.dense({inputShape: [windowSize], units: 16, activation: 'relu'}));
            model.add(tf.layers.dense({units: 8, activation: 'relu'}));
            model.add(tf.layers.dense({units: 1}));
            model.compile({optimizer: tf.train.adam(0.01), loss: 'meanSquaredError'});
            const tensorXs = tf.tensor2d(xsNorm);
            const tensorYs = tf.tensor2d(ysNorm, [ysNorm.length, 1]);
            await model.fit(tensorXs, tensorYs, {epochs: 60, batchSize: Math.min(8, xsNorm.length), shuffle: true});
            const lastWindow = temps.slice(temps.length - windowSize).map(v => (v - min) / range);
            const inputTensor = tf.tensor2d([lastWindow]);
            const predNorm = model.predict(inputTensor);
            const predArray = await predNorm.array();
            const predValue = predArray[0][0] * range + min;
            tf.dispose([tensorXs, tensorYs, inputTensor, predNorm]);
            model.dispose();
            if(isNaN(predValue)) return null;
            return predValue;
        } catch (err) {
            console.error("خطأ في تدريب النموذج:", err);
            return null;
        }
    }

    function renderChart(labels, temps, originalLength) {
        if(tempChart) tempChart.destroy(); 
        const mainTemps = temps.slice(0, originalLength);
        const predTemp = temps.length > originalLength ? temps[temps.length-1] : NaN;
        const datasets = [{
            label: 'درجة الحرارة °C',
            data: mainTemps,
            backgroundColor: 'rgba(255, 165, 0, 0.2)',
            borderColor: 'rgba(255, 165, 0, 1)',
            borderWidth: 3,
            tension: 0.4,
            fill: true,
            pointBackgroundColor: 'white',
            pointRadius: 6
        }];
        if(!isNaN(predTemp)) {
            const predDataArray = new Array(mainTemps.length).fill(NaN);
            predDataArray.push(predTemp);
            datasets.push({
                label: 'تنبؤ',
                data: predDataArray,
                borderDash: [6,4],
                borderWidth: 2,
                tension: 0.4,
                pointRadius: 8,
                pointStyle: 'rectRounded',
                showLine: true,
                fill: false
            });
        }
        tempChart = new Chart(ctx, {
            type: 'line',
            data: { labels: labels, datasets: datasets },
            options: {
                responsive: true,
                plugins: {
                    legend: { labels: { color: 'white' } },
                    title: { display: true, text: 'توقعات درجة الحرارة لليوم', color: 'white' }
                },
                scales: {
                    x: { ticks: { color: 'white' }, grid: { color: 'rgba(255,255,255,0.2)' } },
                    y: { ticks: { color: 'white' }, grid: { color: 'rgba(255,255,255,0.2)' } }
                }
            }
        });
    }

    function renderAIChart(realTemps, predictedValue) {
      const aiCtx = document.getElementById('aiChart').getContext('2d');
      if (aiChart) aiChart.destroy();
      const labels = realTemps.map((_, i) => `T${i + 1}`);
      labels.push("تنبؤ AI");
      aiChart = new Chart(aiCtx, {
        type: 'bar',
        data: {
          labels: labels,
          datasets: [
            {
              label: 'الحرارة الفعلية (°C)',
              data: realTemps,
              backgroundColor: 'rgba(255, 255, 255, 0.4)',
              borderColor: 'white',
              borderWidth: 1,
              borderRadius: 10
            },
            {
              label: 'توقع الذكاء الاصطناعي (°C)',
              data: Array(realTemps.length).fill(null).concat(predictedValue),
              backgroundColor: 'rgba(255, 215, 0, 0.8)',
              borderColor: '#ffcc00',
              borderWidth: 2,
              borderRadius: 10
            }
          ]
        },
        options: {
          plugins: {
            legend: { labels: { color: 'white' } },
            title: { display: true, text: 'مقارنة التنبؤ بالذكاء الاصطناعي', color: 'white' }
          },
          scales: {
            x: { ticks: { color: 'white' } },
            y: { ticks: { color: 'white' } }
          }
        }
      });
    }
*/


>
    const apiKey = "5559cf41152a0a98168aaf2240a76c59"; 
    const cityInput = document.getElementById("cityInput");
    const searchBtn = document.getElementById("searchBtn");
    const weatherResult = document.getElementById("weatherResult");
    const ctx = document.getElementById('tempChart').getContext('2d');

    let tempChart; 
    let aiChart;

    weatherResult.style.display = "none";
    document.getElementById("tempChart").style.display = "none";
    document.getElementById("aiChart").style.display = "none";

    searchBtn.addEventListener("click", () => {
        const city = cityInput.value.trim();
        if(city === "") {
            alert("من فضلك ادخل اسم المدينة");
            return;
        }
        fetchWeather(city);
    });

    async function fetchWeather(city) {
        const url = `https://api.openweathermap.org/data/2.5/forecast?q=${encodeURIComponent(city)}&appid=${apiKey}&units=metric&lang=ar`;

        try {
            const response = await fetch(url);
            const data = await response.json();

            if(data.cod === "404") {
                weatherResult.innerHTML = "المدينة غير موجودة";
                weatherResult.style.display = "block";
                return;
            }

            const current = data.list[0];
            const temp = current.main.temp;
            const description = current.weather[0].description;
            const humidity = current.main.humidity;
            const wind = current.wind.speed;

            const labels = data.list.slice(0, 8).map(item => item.dt_txt.split(" ")[1].slice(0,5));
            const temps = data.list.slice(0, 8).map(item => item.main.temp);

            const predicted = await trainAndPredict(temps);

            weatherResult.style.display = "block";
            document.getElementById("tempChart").style.display = "block";
            document.getElementById("aiChart").style.display = "block";

            weatherResult.innerHTML = `
                <p>المدينة: <strong>${city}</strong></p>
                <p>درجة الحرارة الحالية: <strong>${temp}°C</strong></p>
                <p>الطقس: <strong>${description}</strong></p>
                <p>الرطوبة: <strong>${humidity}%</strong></p>
                <p>الرياح: <strong>${wind} m/s</strong></p>
            `;

            const aiBox = document.getElementById("aiPrediction");
            if (predicted !== null) {
                aiBox.innerHTML = `🌡️ درجة الحرارة المتوقعة للفترة القادمة: <strong>${predicted.toFixed(1)}°C</strong>`;
            } else {
                aiBox.innerHTML = `⚠️ لم يتمكن الذكاء الاصطناعي من التنبؤ بالحرارة`;
            }

            if (predicted !== null) renderAIChart(temps, predicted);

            const labelsWithPred = labels.slice();
            labelsWithPred.push("تنبؤ");
            const tempsWithPred = temps.slice();
            tempsWithPred.push(predicted !== null ? predicted : NaN);

            renderChart(labelsWithPred, tempsWithPred, temps.length);
        } catch (error) {
            weatherResult.innerHTML = "حدث خطأ حاول مرة أخرى";
            weatherResult.style.display = "block";
            console.error(error);
        }
    }

    // 🔥 تم استبدال TensorFlow بـ ml5.js هنا
    async function trainAndPredict(temps) {
        try {
            if (!window.ml5) return null;

            const windowSize = 4;
            if (temps.length < windowSize + 1) {
                const avg = temps.reduce((a, b) => a + b, 0) / temps.length;
                return avg;
            }

            const xs = [];
            const ys = [];

            for (let i = 0; i <= temps.length - (windowSize + 1); i++) {
                const window = temps.slice(i, i + windowSize);
                const target = temps[i + windowSize];
                xs.push(window);
                ys.push(target);
            }

            const allValues = temps.slice();
            const min = Math.min(...allValues);
            const max = Math.max(...allValues);
            const range = max - min || 1;

            const xsNorm = xs.map(arr => arr.map(v => (v - min) / range));
            const ysNorm = ys.map(v => (v - min) / range);

            const options = {
                task: 'regression',
                debug: false,
                learningRate: 0.01,
                hiddenUnits: 16
            };

            const nn = ml5.neuralNetwork(options);

            for (let i = 0; i < xsNorm.length; i++) {
                nn.addData(xsNorm[i], [ysNorm[i]]);
            }

            await new Promise(resolve => nn.normalizeData(resolve));
            await new Promise(resolve => nn.train({ epochs: 60 }, resolve));

            const lastWindow = temps
                .slice(temps.length - windowSize)
                .map(v => (v - min) / range);

            const result = await new Promise(resolve => {
                nn.predict(lastWindow, (err, res) => {
                    if (err) {
                        console.error("خطأ في التنبؤ:", err);
                        resolve(null);
                    } else {
                        resolve(res[0].value);
                    }
                });
            });

            if (result == null || isNaN(result)) return null;

            const predValue = result * range + min;
            return predValue;
        } catch (err) {
            console.error("خطأ في تدريب النموذج:", err);
            return null;
        }
    }

    function renderChart(labels, temps, originalLength) {
        if(tempChart) tempChart.destroy(); 
        const mainTemps = temps.slice(0, originalLength);
        const predTemp = temps.length > originalLength ? temps[temps.length-1] : NaN;
        const datasets = [{
            label: 'درجة الحرارة °C',
            data: mainTemps,
            backgroundColor: 'rgba(255, 165, 0, 0.2)',
            borderColor: 'rgba(255, 165, 0, 1)',
            borderWidth: 3,
            tension: 0.4,
            fill: true,
            pointBackgroundColor: 'white',
            pointRadius: 6
        }];
        if(!isNaN(predTemp)) {
            const predDataArray = new Array(mainTemps.length).fill(NaN);
            predDataArray.push(predTemp);
            datasets.push({
                label: 'تنبؤ',
                data: predDataArray,
                borderDash: [6,4],
                borderWidth: 2,
                tension: 0.4,
                pointRadius: 8,
                pointStyle: 'rectRounded',
                showLine: true,
                fill: false
            });
        }
        tempChart = new Chart(ctx, {
            type: 'line',
            data: { labels: labels, datasets: datasets },
            options: {
                responsive: true,
                plugins: {
                    legend: { labels: { color: 'white' } },
                    title: { display: true, text: 'توقعات درجة الحرارة لليوم', color: 'white' }
                },
                scales: {
                    x: { ticks: { color: 'white' }, grid: { color: 'rgba(255,255,255,0.2)' } },
                    y: { ticks: { color: 'white' }, grid: { color: 'rgba(255,255,255,0.2)' } }
                }
            }
        });
    }

    function renderAIChart(realTemps, predictedValue) {
      const aiCtx = document.getElementById('aiChart').getContext('2d');
      if (aiChart) aiChart.destroy();
      const labels = realTemps.map((_, i) => `T${i + 1}`);
      labels.push("تنبؤ AI");
      aiChart = new Chart(aiCtx, {
        type: 'bar',
        data: {
          labels: labels,
          datasets: [
            {
              label: 'الحرارة الفعلية (°C)',
              data: realTemps,
              backgroundColor: 'rgba(255, 255, 255, 0.4)',
              borderColor: 'white',
              borderWidth: 1,
              borderRadius: 10
            },
            {
              label: 'توقع الذكاء الاصطناعي (°C)',
              data: Array(realTemps.length).fill(null).concat(predictedValue),
              backgroundColor: 'rgba(255, 215, 0, 0.8)',
              borderColor: '#ffcc00',
              borderWidth: 2,
              borderRadius: 10
            }
          ]
        },
        options: {
          plugins: {
            legend: { labels: { color: 'white' } },
            title: { display: true, text: 'مقارنة التنبؤ بالذكاء الاصطناعي', color: 'white' }
          },
          scales: {
            x: { ticks: { color: 'white' } },
            y: { ticks: { color: 'white' } }
          }
        }
      });
    }
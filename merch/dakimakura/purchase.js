const purchaseCopy={
es:{"productName": "Funda dakimakura de Kousuke", "coverOnly": "Solo incluye la funda. El relleno se vende por separado.", "terms": "Términos", "region": "Idioma", "kicker": "Comprar", "shippingTitle": "Datos de envío", "firstName": "Nombre", "lastName": "Apellidos", "email": "Correo electrónico", "phone": "Teléfono", "country": "País o región de envío", "address1": "Dirección", "address2": "Dirección adicional (opcional)", "city": "Ciudad", "state": "Estado o provincia", "postal": "Código postal", "quantity": "Cantidad", "summary": "Tu pedido", "product": "Producto", "shipping": "Envío", "calculated": "Se calcula a continuación", "total": "Total", "acceptBefore": "Acepto los", "acceptAfter": "."},
 en:{productName:"Kousuke Daki Cover",coverOnly:"Cover only. Inner pillow is not included and must be purchased separately.",terms:"Terms",region:"Region",kicker:"Purchase",shippingTitle:"Shipping information",firstName:"First name",lastName:"Last name",email:"Email",phone:"Phone number",country:"Shipping country or region",address1:"Address line 1",address2:"Address line 2 (optional)",city:"City",state:"State / province / region",postal:"Postal code",quantity:"Quantity",summary:"Your order",product:"Product",shipping:"Shipping",calculated:"Calculated next",total:"Total",acceptBefore:"I agree to the ",acceptAfter:"."},
 ja:{productName:"光佑 抱き枕カバー",coverOnly:"カバーのみの販売です。中身の抱き枕本体は付属しないため、別途ご用意ください。",terms:"利用規約",region:"地域",kicker:"購入",shippingTitle:"配送先情報",firstName:"名",lastName:"姓",email:"メールアドレス",phone:"電話番号",country:"配送先の国・地域",address1:"町名・番地",address2:"建物名・部屋番号（任意）",city:"市区町村",state:"都道府県",postal:"郵便番号",quantity:"数量",summary:"ご注文内容",product:"商品",shipping:"送料",calculated:"次の画面で計算",total:"合計",acceptBefore:"",acceptAfter:"に同意します。"},
 ko:{productName:"코우스케 다키마쿠라 커버",coverOnly:"커버만 판매합니다. 내부 베개는 포함되지 않으며 별도로 구매해야 합니다.",terms:"이용약관",region:"지역",kicker:"구매",shippingTitle:"배송 정보",firstName:"이름",lastName:"성",email:"이메일",phone:"전화번호",country:"배송 국가 또는 지역",address1:"도로명 주소",address2:"상세 주소 (선택)",city:"시/군/구",state:"도/광역시",postal:"우편번호",quantity:"수량",summary:"주문 내역",product:"상품",shipping:"배송비",calculated:"다음 단계에서 계산",total:"합계",acceptBefore:"",acceptAfter:"에 동의합니다."},
 "zh-Hant":{productName:"光佑抱枕套",coverOnly:"本商品僅含抱枕套，不含枕芯，請另行購買。",terms:"服務條款",region:"地區",kicker:"購買",shippingTitle:"配送資訊",firstName:"名字",lastName:"姓氏",email:"電子郵件",phone:"電話號碼",country:"配送國家或地區",address1:"地址第1行",address2:"地址第2行（選填）",city:"城市／鄉鎮",state:"縣市／地區",postal:"郵遞區號",quantity:"數量",summary:"您的訂單",product:"商品",shipping:"運費",calculated:"下一步計算",total:"總計",acceptBefore:"我同意",acceptAfter:"。"},
 "zh-Hans":{productName:"光佑抱枕套",coverOnly:"本商品仅包含抱枕套，不包含枕芯，请另行购买。",terms:"服务条款",region:"地区",kicker:"购买",shippingTitle:"配送信息",firstName:"名字",lastName:"姓氏",email:"电子邮箱",phone:"电话号码",country:"配送国家或地区",address1:"地址第1行",address2:"地址第2行（选填）",city:"城市／区县",state:"省／市／地区",postal:"邮政编码",quantity:"数量",summary:"您的订单",product:"商品",shipping:"运费",calculated:"下一步计算",total:"总计",acceptBefore:"我同意",acceptAfter:"。"}
};
let supportedCountries=[];
const purchaseShippingOrigin={
es:{shipsFrom:"Enviado desde",shippingOrigin:"Tokio, Japón",madeInHongKong:"Fabricado en Hong Kong"},
en:{shipsFrom:"Ships from",shippingOrigin:"Tokyo, Japan",madeInHongKong:"Made in Hong Kong"},
ja:{shipsFrom:"発送元",shippingOrigin:"日本・東京",madeInHongKong:"香港製"},
ko:{shipsFrom:"발송지",shippingOrigin:"일본 도쿄",madeInHongKong:"홍콩에서 제조"},
"zh-Hant":{shipsFrom:"出貨地",shippingOrigin:"日本東京",madeInHongKong:"香港製造"},
"zh-Hans":{shipsFrom:"发货地",shippingOrigin:"日本东京",madeInHongKong:"香港制造"}};
Object.entries(purchaseShippingOrigin).forEach(([lang,words])=>Object.assign(purchaseCopy[lang],words));
const addressFormats={
 US:{city:"City",region:"State",postal:"ZIP code",regionRequired:true,postalRequired:true},
 CA:{city:"City",region:"Province or territory",postal:"Postal code",regionRequired:true,postalRequired:true},
 JP:{city:"City / ward / town",region:"Prefecture",postal:"Postal code",regionRequired:true,postalRequired:true},
 KR:{city:"City / district",region:"Province / metropolitan city",postal:"Postal code",regionRequired:true,postalRequired:true},
 TW:{city:"District / township",region:"City / county",postal:"Postal code",regionRequired:true,postalRequired:true},
 CN:{city:"City / district",region:"Province / municipality",postal:"Postal code",regionRequired:true,postalRequired:true},
 GB:{city:"Town / city",region:"County (optional)",postal:"Postcode",regionRequired:false,postalRequired:true},
 AU:{city:"Suburb / city",region:"State or territory",postal:"Postcode",regionRequired:true,postalRequired:true},
 HK:{city:"District",region:"Region (optional)",postal:"Postal code (optional)",regionRequired:false,postalRequired:false},
 SG:{city:"City",region:"Region (optional)",postal:"Postal code",regionRequired:false,postalRequired:true}
};
const purchasePicker=document.querySelector("#language"),countryPicker=document.querySelector("#country"),quantity=document.querySelector("#quantity");
function purchaseLanguage(){return purchasePicker.value||localStorage.getItem("kousuke-language")||"en"}
function populateCountries(selected){const lang=purchaseLanguage(),names=new Intl.DisplayNames([lang],{type:"region"}),collator=new Intl.Collator(lang,{sensitivity:"base"}),preferredCountry={es:"ES",ja:"JP",ko:"KR","zh-Hant":"TW","zh-Hans":"CN"}[lang];const countries=supportedCountries.map(code=>({code,name:names.of(code)||code})).sort((a,b)=>Number(b.code===preferredCountry)-Number(a.code===preferredCountry)||collator.compare(a.name,b.name));countryPicker.replaceChildren(new Option("—", ""),...countries.map(({code,name})=>new Option(name,code)));countryPicker.value=selected||""}
function setShippingCountries(countries){const saved=countryPicker.value||localStorage.getItem("kousuke-country")||"US";supportedCountries=[...new Set(countries)];populateCountries(supportedCountries.includes(saved)?saved:supportedCountries.includes("US")?"US":"");updateAddressFormat();}
function updateAddressFormat(){const format=addressFormats[countryPicker.value]||{city:"City",region:"State / province / region",postal:"Postal code",regionRequired:false,postalRequired:true};const region=document.querySelector("#region"),postal=document.querySelector("#postalCode");if(purchaseLanguage()==="en"){document.querySelector('label[for="city"]').textContent=format.city;document.querySelector('label[for="region"]').textContent=format.region;document.querySelector('label[for="postalCode"]').textContent=format.postal}region.required=format.regionRequired;postal.required=format.postalRequired}
function updatePurchaseCopy(){const lang=purchaseLanguage(),words=purchaseCopy[lang]||purchaseCopy.en,count=Number(quantity.value)||1,formatted=`$${(65*count).toFixed(2)} USD`;document.documentElement.lang=lang;document.title=`${words.kicker} · ${words.productName}`;document.querySelectorAll("[data-purchase-copy]").forEach(el=>el.textContent=words[el.dataset.purchaseCopy]);document.querySelector("#subtotal").textContent=formatted;document.querySelector("#total").textContent=`${formatted} + ${words.shipping.toLowerCase()}`;const selected=countryPicker.value;populateCountries(selected);updateAddressFormat()}
countryPicker.addEventListener("change",()=>{localStorage.setItem("kousuke-country",countryPicker.value);updateAddressFormat()});
quantity.addEventListener("input",updatePurchaseCopy);
window.addEventListener("kousuke:language",updatePurchaseCopy);
populateCountries(localStorage.getItem("kousuke-country")||"US");updatePurchaseCopy();
